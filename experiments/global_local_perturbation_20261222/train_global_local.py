#!/usr/bin/env python3
"""FedAvg using previous-local to current-global prototype shifts."""
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from fastreid.data.common import CommDataset
from fastreid.data.build import fast_batch_collator
from fastreid.data.transforms import build_transforms
from fastreid.modeling import build_model
from fastreid.federated.training import make_cfg
from fastreid.federated.rng import preserve_rng
from experiments.view_methods_20261220.view_trainer import adapt_source,replace_once


def perturbed_triplet(features,labels,direction,alpha,paths):
    features=features.flatten(1).float(); anchor=features+float(alpha)*direction[labels]
    dist=torch.cdist(anchor,features,p=2); same=labels[:,None].eq(labels[None,:])
    different=torch.tensor([[a != b for b in paths] for a in paths],dtype=torch.bool,device=labels.device)
    positive=same & different; negative=~same
    valid=positive.any(1) & negative.any(1)
    if not valid.any(): return features.sum()*0
    return F.softplus(dist[valid].masked_fill(~positive[valid],float('-inf')).max(1).values-dist[valid].masked_fill(~negative[valid],float('inf')).min(1).values).mean()


def directions_for_round(s,clients,cfgs,states,global_backbone,round_number):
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


def main():
    import fastreid.federated.training as trainer
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args();s=yaml.safe_load(Path(args.config).read_text())
    if s.get('METHOD')!='fedavg' or s.get('CLIENT_SPLIT')!='view' or s.get('CAMERA_OBJECTIVE')!='baseline':raise ValueError('Expected two-view baseline FedAvg')
    source=adapt_source(Path(trainer.__file__).read_text())
    source=replace_once(source,"        round_start_global = global_backbone\n","        round_start_global = global_backbone\n        gl_directions = directions_for_round(s, clients, cfgs, states, global_backbone, round_no + 1) if round_no > 0 else None\n")
    source=replace_once(source,"            captured = {}\n            handles = []\n","            captured = {}\n            handles = []\n            if gl_directions is not None: handles.append(model.backbone.register_forward_hook(lambda module, inputs, output: captured.__setitem__('gl_feature', output)))\n")
    source=replace_once(source,"                        extra = None\n                        if objective == 'moon'","                        extra = None if gl_directions is None else perturbed_triplet(captured['gl_feature'], batch_data['targets'], gl_directions[name], s['VIEW_ALPHA'], batch_data['img_paths'])\n                        if extra is not None: loss = loss + s['VIEW_LAMBDA'] * extra\n                        if objective == 'moon'")
    source=replace_once(source,"                        if extra is not None: loss = loss + s['OBJECTIVE_WEIGHT'] * extra","                        if extra is not None and objective != 'baseline': loss = loss + s['OBJECTIVE_WEIGHT'] * extra")
    trainer.directions_for_round=directions_for_round;trainer.perturbed_triplet=perturbed_triplet
    exec(compile(source,trainer.__file__,'exec'),trainer.__dict__);trainer.train(s)
if __name__=='__main__':main()
