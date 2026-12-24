"""Prototype-direction perturbations retained from the original experiments."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from fastreid.data.common import CommDataset
from fastreid.data.build import fast_batch_collator
from fastreid.data.transforms import build_transforms
from fastreid.modeling import build_model
from .rng import preserve_rng


def make_cfg(*args, **kwargs):
    from .training import make_cfg as build_cfg
    return build_cfg(*args, **kwargs)


def oracle_directions_for_round(settings, data, clients, cfg, global_backbone):
    # Evaluate every training image exactly once using a frozen global backbone.
    with preserve_rng():
        model = build_model(make_cfg(settings, len({x[1] for x in clients['Aerial']}), False))
        model.backbone.load_state_dict(global_backbone)
        model.eval()
        ds = CommDataset(data, build_transforms(cfg, is_train=False), relabel=True)
        loader = DataLoader(ds, batch_size=settings['BATCH_SIZE'], num_workers=settings['WORKERS'], collate_fn=fast_batch_collator)
        sums = torch.zeros((2, ds.num_classes, cfg.MODEL.BACKBONE.FEAT_DIM), device=model.device)
        counts = torch.zeros((2, ds.num_classes), device=model.device)
        with torch.no_grad():
            for batch in loader:
                images = batch['images'].to(model.device)
                images = (images - model.pixel_mean) / model.pixel_std
                features = model.backbone(images).flatten(1).float()
                labels = batch['targets'].to(model.device)
                for view_index, view in enumerate(('Aerial', 'Ground')):
                    mask = torch.tensor([v == view for v in batch['viewids']], device=model.device)
                    sums[view_index].index_add_(0, labels[mask], features[mask])
                    counts[view_index].index_add_(0, labels[mask], torch.ones_like(labels[mask], dtype=torch.float))
        both = (counts[0] > 0) & (counts[1] > 0)
        delta = sums[1] / counts[1].clamp(min=1)[:, None] - sums[0] / counts[0].clamp(min=1)[:, None]
        result = {}
        for name in ('Aerial', 'Ground'):
            local_ids = sorted({item[1] for item in clients[name]})
            indices = torch.tensor([ds.pid_dict[pid] for pid in local_ids], device=model.device)
            result[name] = (delta[indices].detach(), both[indices].detach())
            print('prototype client={} shared_ids={}/{} images={}'.format(name, int(both[indices].sum()), len(local_ids), len(clients[name])), flush=True)
        return result


def oracle_perturb_triplet(features, labels, delta, available, view, alpha):
    # Features are pre-neck backbone outputs; sampled original features remain differentiable.
    features = features.flatten(1).float()
    valid = available[labels]
    if not valid.any():
        return features.sum() * 0
    sign = 1.0 if view == 'Aerial' else -1.0
    anchor = features[valid] + sign * float(alpha) * delta[labels[valid]]
    dist = torch.cdist(anchor, features, p=2)
    same = labels[valid, None].eq(labels[None, :])
    if not (~same).any(1).all():
        raise ValueError('Perturbed triplet requires at least two identities')
    positive = dist.masked_fill(~same, float('-inf')).max(1).values
    negative = dist.masked_fill(same, float('inf')).min(1).values
    return F.softplus(positive - negative).mean()


def mean_prototype(sums, counts):
    if (counts <= 0).any(): raise ValueError('Missing local ID prototype')
    return (sums / counts[:, None]).mean(dim=0)


def mean_directions(settings, data, clients, cfg, global_backbone):
    # Each client averages its own ID prototypes, without any cross-client ID matching.
    with preserve_rng():
        model=build_model(make_cfg(settings,len({x[1] for x in clients['Aerial']}),False))
        model.backbone.load_state_dict(global_backbone); model.eval()
        means={}; num_ids={}
        with torch.no_grad():
            for view in ('Aerial','Ground'):
                ds=CommDataset(clients[view],build_transforms(cfg,is_train=False),relabel=True)
                loader=DataLoader(ds,batch_size=settings['BATCH_SIZE'],num_workers=settings['WORKERS'],collate_fn=fast_batch_collator)
                sums=torch.zeros((ds.num_classes,cfg.MODEL.BACKBONE.FEAT_DIM),device=model.device)
                counts=torch.zeros(ds.num_classes,device=model.device)
                for batch in loader:
                    images=batch['images'].to(model.device)
                    images=(images-model.pixel_mean)/model.pixel_std
                    labels=batch['targets'].to(model.device)
                    features=model.backbone(images).flatten(1).float()
                    sums.index_add_(0,labels,features)
                    counts.index_add_(0,labels,torch.ones_like(labels,dtype=torch.float))
                means[view]=mean_prototype(sums,counts);num_ids[view]=ds.num_classes
                print('mean_view client={} local_ids={} images={}'.format(view,ds.num_classes,len(clients[view])),flush=True)
        delta=(means['Ground']-means['Aerial']).detach()
        print('mean_view direction_norm={:.6f}'.format(delta.norm().item()),flush=True)
        return {view:(delta.expand(num_ids[view],-1),torch.ones(num_ids[view],dtype=torch.bool,device=model.device)) for view in ('Aerial','Ground')}


def prototype_perturbed_triplet(features,labels,direction,alpha,paths):
    features=features.flatten(1).float(); anchor=features+float(alpha)*direction[labels]
    dist=torch.cdist(anchor,features,p=2); same=labels[:,None].eq(labels[None,:])
    different=torch.tensor([[a != b for b in paths] for a in paths],dtype=torch.bool,device=labels.device)
    positive=same & different; negative=~same
    valid=positive.any(1) & negative.any(1)
    if not valid.any(): return features.sum()*0
    return F.softplus(dist[valid].masked_fill(~positive[valid],float('-inf')).max(1).values-dist[valid].masked_fill(~negative[valid],float('inf')).min(1).values).mean()


def global_local_directions_for_round(s,clients,cfgs,states,global_backbone,round_number):
    global_protos={};local_protos={};local_ids={}
    with preserve_rng():
        for name in ('Aerial','Ground'):
            cfg=cfgs[name]; data=clients[name]
            ds=CommDataset(data,build_transforms(cfg,is_train=False),relabel=True)
            loader=DataLoader(ds,batch_size=s['BATCH_SIZE'],num_workers=s['WORKERS'],collate_fn=fast_batch_collator)
            g=build_model(make_cfg(s,ds.num_classes,False));g.backbone.load_state_dict(global_backbone);g.eval()
            loc=build_model(make_cfg(s,ds.num_classes,False));loc.load_state_dict(states[name]);loc.eval()
            dims=cfg.MODEL.BACKBONE.FEAT_DIM; sum_g=torch.zeros((ds.num_classes,dims),device=g.device); sum_l=torch.zeros_like(sum_g);count=torch.zeros(ds.num_classes,device=g.device)
            with torch.no_grad():
                for b in loader:
                    images=b['images'].to(g.device);images=(images-g.pixel_mean)/g.pixel_std; labels=b['targets'].to(g.device)
                    fg=g.backbone(images).flatten(1).float();fl=loc.backbone(images).flatten(1).float()
                    sum_g.index_add_(0,labels,fg);sum_l.index_add_(0,labels,fl);count.index_add_(0,labels,torch.ones_like(labels,dtype=torch.float))
            if (count==0).any():raise ValueError('Missing local identity')
            global_protos[name]=(sum_g/count[:,None]).detach();local_protos[name]=(sum_l/count[:,None]).detach();local_ids[name]=list(ds.pids)
            print('global_local prototypes round={} client={} ids={} images={}'.format(round_number,name,ds.num_classes,len(data)),flush=True)
            del g,loc,loader
    directions={name:(global_protos[name]-local_protos[name]).detach() for name in ('Aerial','Ground')}
    # ID matching is used only in the diagnostics below, never by the training loss.
    amap={pid:i for i,pid in enumerate(local_ids['Aerial'])};gmap={pid:i for i,pid in enumerate(local_ids['Ground'])};shared=sorted(set(amap)&set(gmap))
    report={'round':round_number,'shared_ids':len(shared),'definition':'oracle direction is current-global opposite-view minus own-view; diagnostics only','clients':{}}
    if shared:
        ai=torch.tensor([amap[p] for p in shared],device=global_protos['Aerial'].device);gi=torch.tensor([gmap[p] for p in shared],device=global_protos['Ground'].device)
        oracle=(global_protos['Ground'][gi]-global_protos['Aerial'][ai]).detach()
        for name,idx,sign in [('Aerial',ai,1),('Ground',gi,-1)]:
            d=directions[name][idx];o=sign*oracle;dn=d.norm(dim=1);on=o.norm(dim=1);valid=(dn>1e-12)&(on>1e-12);cos=F.cosine_similarity(d[valid],o[valid],dim=1)
            report['clients'][name]={'valid_ids':int(valid.sum()),'global_local_norm_mean':float(dn.mean()),'oracle_norm_mean':float(on.mean()),'cosine_mean':float(cos.mean()) if cos.numel() else None,'cosine_median':float(cos.median()) if cos.numel() else None,'cosine_positive_fraction':float((cos>0).float().mean()) if cos.numel() else None}
    with (Path(s['OUTPUT'])/'direction_diagnostics.jsonl').open('a') as f:f.write(json.dumps(report,allow_nan=False)+'\n')
    print('direction_diagnostics '+json.dumps(report,allow_nan=False),flush=True)
    return directions
