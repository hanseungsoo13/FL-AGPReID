#!/usr/bin/env python3
"""Compare centralized VDT and single-view-batch head ablations on CARGO test."""
import argparse
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from fastreid.data.common import CommDataset
from fastreid.data.build import fast_batch_collator
from fastreid.data.transforms import build_transforms
from fastreid.federated.data import cargo_split
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model


def extract_layers(checkpoint_path, items, metadata, name, destination, device, batch_size):
    import time
    t0=time.time(); print('{} loading checkpoint {}'.format(name,checkpoint_path),flush=True)
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    print('{} checkpoint loaded in {:.1f}s'.format(name,time.time()-t0),flush=True)
    state = ckpt['clients']['Aerial']
    settings = ckpt['settings'].copy(); settings['DEVICE'] = device
    cfg = make_cfg(settings, state['heads.weight'].shape[0], False)
    print('{} building model'.format(name),flush=True)
    model = build_model(cfg); print('{} model built; loading state'.format(name),flush=True); model.load_state_dict(state)
    print('{} state loaded'.format(name),flush=True)
    if ckpt.get('global_backbone') is not None: model.backbone.load_state_dict(ckpt['global_backbone'])
    model.eval()
    blocks = model.backbone.blocks
    n, layers, dim = len(items), len(blocks), model.backbone.embed_dim
    tmp = destination / (name + '.layers.tmp')
    features = np.memmap(str(tmp), dtype='float32', mode='w+', shape=(n, layers, dim))
    ds = CommDataset(items, build_transforms(cfg, is_train=False), relabel=False)
    loader = DataLoader(ds, batch_size=batch_size, num_workers=4, collate_fn=fast_batch_collator, pin_memory=False)
    captured = []
    hooks = []
    def hook(_, __, output): captured.append(output)
    for block in blocks: hooks.append(block.register_forward_hook(hook))
    offset = 0
    with torch.no_grad():
        for batch in loader:
            images = batch['images'].to(device)
            images = (images-model.pixel_mean)/model.pixel_std
            cams = batch['camids'].to(device)
            captured[:] = []
            model.backbone(images, cams)
            if len(captured) != layers: raise RuntimeError('Expected {} transformer layers, captured {}'.format(layers,len(captured)))
            bs = images.shape[0]
            for li, tokens in enumerate(captured):
                # VDT's inner_sub already replaces CLS with CLS - View after
                # every block. The official evaluator then applies final norm
                # to both tokens and subtracts them once more at the output.
                if li == layers - 1:
                    tokens = model.backbone.norm(tokens)
                    vec = tokens[:,0]-tokens[:,1]
                elif model.backbone.inner_sub:
                    vec = tokens[:,0]
                else:
                    vec = tokens[:,0]-tokens[:,1]
                vec = F.normalize(vec, dim=1)
                features[offset:offset+bs,li] = vec.float().cpu().numpy()
            offset += bs
            if offset % (batch_size*50) < bs: print('{} extracted {}/{}'.format(name,offset,n),flush=True)
    for h in hooks: h.remove()
    features.flush(); del features
    del model, loader, ds
    print('{} feature extraction complete: {}'.format(name,n),flush=True)
    return tmp


def cka(x,y,indices,device):
    # Deterministic subsampling keeps layer-wise CKA practical on the full test set.
    a=torch.as_tensor(np.array(x[indices],copy=True),device=device,dtype=torch.float32)
    b=torch.as_tensor(np.array(y[indices],copy=True),device=device,dtype=torch.float32)
    a=a-a.mean(0,keepdim=True); b=b-b.mean(0,keepdim=True)
    xx=a.T@a; yy=b.T@b; xy=a.T@b
    denom=torch.norm(xx)*torch.norm(yy)
    return float(((torch.norm(xy)**2)/denom).item()) if denom.item() else 0.


def covariance_stats(x, labels, device):
    # Within + between decomposition, vectorized on GPU rather than scanning every ID.
    values, inverse, counts=np.unique(labels,return_inverse=True,return_counts=True)
    t=torch.as_tensor(np.array(x,copy=True),device=device,dtype=torch.float32)
    inv=torch.as_tensor(inverse,device=device,dtype=torch.long)
    count=torch.as_tensor(counts,device=device,dtype=torch.float32)
    sums=torch.zeros((len(values),t.shape[1]),device=device,dtype=torch.float32)
    sums.index_add_(0,inv,t)
    means=sums/count[:,None]; grand=t.mean(0)
    centered=t-grand
    total=centered.T@centered
    delta=means-grand
    between=(delta*count[:,None]).T@delta
    within=total-between
    def stats(mat):
        mat=(mat+mat.T)*.5
        eig=torch.symeig(mat,eigenvectors=False)[0].clamp_min_(0)
        tr=eig.sum(); p=eig/tr.clamp_min(1e-30)
        entropy=-(p[p>0]*torch.log(p[p>0])).sum()
        return {'trace_per_image':float((tr/len(labels)).item()),'effective_rank':float(torch.exp(entropy).item()),'top10_variance_fraction':float((eig[-10:].sum()/tr.clamp_min(1e-30)).item())}
    return {'intra_id':stats(within),'inter_id':stats(between),'total':stats(total)}


def retrieval_margins(f, q, g, qidx, gidx, device):
    output={}
    for qv,gv,lab in (('Aerial','Ground','AG'),('Ground','Aerial','GA')):
        qrows=np.asarray([i for i,item in enumerate(q) if item[3]==qv],dtype=np.int64)
        grows=np.asarray([i for i,item in enumerate(g) if item[3]==gv],dtype=np.int64)
        gf=torch.as_tensor(np.array(f[gidx[grows]],copy=True),device=device,dtype=torch.float32)
        gids=np.asarray([g[i][1] for i in grows]); gcams=np.asarray([g[i][2] for i in grows]); gnames=np.asarray([os.path.basename(g[i][0]) for i in grows])
        margins=[]; pos_scores=[]; neg_scores=[]; invalid=0
        for start in range(0,len(qrows),128):
            rows=qrows[start:start+128]
            qf=torch.as_tensor(np.array(f[qidx[rows]],copy=True),device=device,dtype=torch.float32)
            sims=qf@gf.T
            for j,qi in enumerate(rows):
                item=q[qi]; valid=(gnames!=os.path.basename(item[0])) & ~((gids==item[1]) & (gcams==item[2]))
                pos=valid & (gids==item[1]); neg=valid & (gids!=item[1])
                if not pos.any() or not neg.any(): invalid+=1; continue
                pos_t=torch.as_tensor(pos,device=device); neg_t=torch.as_tensor(neg,device=device)
                ps=float(sims[j][pos_t].max().item()); ns=float(sims[j][neg_t].max().item())
                pos_scores.append(ps); neg_scores.append(ns); margins.append(ps-ns)
        output[lab]={'valid_queries':len(margins),'invalid_queries':invalid,'positive_similarity_mean':float(np.mean(pos_scores)),'hard_negative_similarity_mean':float(np.mean(neg_scores)),'hard_negative_margin_mean':float(np.mean(margins)),'hard_negative_margin_median':float(np.median(margins)),'nonpositive_margin_fraction':float(np.mean(np.asarray(margins)<=0))}
    return output


def main(cfg):
    out=Path(cfg['OUTPUT'])
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.load(open(cfg['MANIFEST']))['samples']
    # The manifest is the de-duplicated union of official query and gallery.
    items=[(x['path'],int(x['id']),int(x['camera']),x['view']) for x in manifest]
    labels=np.asarray([x[1] for x in items]); views=np.asarray([x[3] for x in items]); cams=np.asarray([x[2] for x in items])
    paths=np.asarray([os.path.basename(x[0]) for x in items])
    if len(set(paths.tolist())) != len(paths): raise ValueError('Test manifest filenames are not unique')
    root=Path(os.path.expanduser(cfg['DATA_ROOT']))
    queries=cargo_split(root/'query'); gallery=cargo_split(root/'gallery')
    path_set=set(paths.tolist())
    q=[x for x in queries if os.path.basename(x[0]) in path_set]
    g=[x for x in gallery if os.path.basename(x[0]) in path_set]
    if len(q)!=len(queries) or len(g)!=len(gallery): raise ValueError('Manifest does not cover official query/gallery')
    index={p:i for i,p in enumerate(paths)}
    qidx=np.asarray([index[os.path.basename(x[0])] for x in q]); gidx=np.asarray([index[os.path.basename(x[0])] for x in g])
    names=cfg['MODELS']; memmaps={}; n=len(items); d=768; layer_count=12
    for name,checkpoint in names.items():
        candidate=out/(name+'.layers.tmp')
        if candidate.exists() and candidate.stat().st_size==n*layer_count*d*4:
            memmaps[name]=candidate; print('Reusing complete extracted features for {}'.format(name),flush=True)
        else:
            memmaps[name]=extract_layers(checkpoint,items,manifest,name,out,cfg['DEVICE'],cfg['BATCH_SIZE'])
    arr={name:np.memmap(str(path),dtype='float32',mode='r',shape=(n,layer_count,d)) for name,path in memmaps.items()}
    result={'protocol':'official CARGO test query/gallery; same-camera positives and duplicate filenames excluded','images':n,'ids':int(len(np.unique(labels))), 'models':{},'layerwise_cka':{},'pairwise_distribution':{}}
    # Per-model ID centroid, covariance, and retrieval margin diagnostics use final VDT layer.
    prototypes={}
    for name,x in arr.items():
        f=np.asarray(x[:,-1,:],dtype=np.float32)
        pid_protos={}; view_protos={v:{} for v in ('Aerial','Ground')}
        for pid in np.unique(labels):
            ix=np.flatnonzero(labels==pid); pid_protos[int(pid)]=F.normalize(torch.from_numpy(f[ix].mean(0)),dim=0).numpy()
            for v in view_protos:
                vi=ix[views[ix]==v]
                if len(vi): view_protos[v][int(pid)]=F.normalize(torch.from_numpy(f[vi].mean(0)),dim=0).numpy()
        common=sorted(set(view_protos['Aerial'])&set(view_protos['Ground']))
        pA=np.stack([view_protos['Aerial'][i] for i in common]); pG=np.stack([view_protos['Ground'][i] for i in common])
        proto_dist=1-np.sum(pA*pG,axis=1)
        cross_centroid=pA@pG.T; np.fill_diagonal(cross_centroid,-np.inf)
        inter_proto=cross_centroid[np.isfinite(cross_centroid)]
        cov=covariance_stats(f,labels,cfg['DEVICE'])
        protocols=retrieval_margins(f,q,g,qidx,gidx,cfg['DEVICE'])
        result['models'][name]={'cross_view_prototype_distance':{'paired_ids':len(common),'cosine_distance_mean':float(proto_dist.mean()),'median':float(np.median(proto_dist)),'p90':float(np.quantile(proto_dist,.9))},'feature_covariance':cov,'cross_view_retrieval_margin':protocols,'feature_distribution':{'within_view_proto_cosine_mean':float(np.mean([np.mean((pA@pA.T)[np.triu_indices(len(common),1)]),(np.mean((pG@pG.T)[np.triu_indices(len(common),1)]))])),'inter_id_cross_view_proto_cosine_mean':float(inter_proto.mean()),'inter_id_cross_view_proto_cosine_p95':float(np.quantile(inter_proto,.95))}}
        prototypes[name]=(pA,pG,common)
        print('Computed final-layer statistics for {}'.format(name),flush=True)
    # Same deterministic image subsets for each representation; centered linear CKA per block.
    keys=list(arr)
    rng=np.random.RandomState(42)
    cka_indices={'all_images':np.sort(rng.choice(n,min(4096,n),replace=False))}
    for view in ('Aerial','Ground'):
        candidates=np.flatnonzero(views==view)
        cka_indices['aerial' if view=='Aerial' else 'ground']=np.sort(rng.choice(candidates,min(2048,len(candidates)),replace=False))
    result['cka_sampling']={'seed':42,'all_images':len(cka_indices['all_images']),'per_view':{'aerial':int(len(cka_indices['aerial'])),'ground':int(len(cka_indices['ground']))}}
    for i in range(len(keys)):
        for j in range(i+1,len(keys)):
            a,b=keys[i],keys[j]; vals=[]
            for li in range(layer_count): vals.append(cka(arr[a][:,li,:],arr[b][:,li,:],cka_indices['all_images'],cfg['DEVICE']))
            result['layerwise_cka'][a+'__'+b]={'layers':list(range(1,layer_count+1)),'all_images':vals,'aerial':[cka(arr[a][:,li,:],arr[b][:,li,:],cka_indices['aerial'],cfg['DEVICE']) for li in range(layer_count)],'ground':[cka(arr[a][:,li,:],arr[b][:,li,:],cka_indices['ground'],cfg['DEVICE']) for li in range(layer_count)]}
            print('CKA complete:',a,b,flush=True)
    # ID prototype distribution comparison: paired cross-view distance and cross-method CKA of prototypes.
    for i in range(len(keys)):
        for j in range(i+1,len(keys)):
            a,b=keys[i],keys[j]; pa=prototypes[a]; pb=prototypes[b]
            ids=sorted(set(pa[2])&set(pb[2])); ia=[pa[2].index(x) for x in ids]; ib=[pb[2].index(x) for x in ids]
            result['pairwise_distribution'][a+'__'+b]={'shared_ids':len(ids),'aerial_prototype_cosine':float(np.mean(np.sum(pa[0][ia]*pb[0][ib],axis=1))),'ground_prototype_cosine':float(np.mean(np.sum(pa[1][ia]*pb[1][ib],axis=1))),'cross_view_prototype_distance_delta_mean':float(np.mean((1-np.sum(pa[0][ia]*pa[1][ia],axis=1))-(1-np.sum(pb[0][ib]*pb[1][ib],axis=1))))}
    with open(out/'feature_analysis.json','w') as f: json.dump(result,f,indent=2,allow_nan=False)
    # Persist compact final-layer features to reproduce/test downstream analyses.
    for name,x in arr.items(): np.savez_compressed(str(out/(name+'_final_features.npz')),features=np.asarray(x[:,-1,:]),labels=labels,views=views,cameras=cams)
    del arr
    for p in memmaps.values(): os.unlink(p)
    print('Saved detailed results:',out/'feature_analysis.json',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config-file',required=True)
    with open(p.parse_args().config_file) as f: main(yaml.safe_load(f))
