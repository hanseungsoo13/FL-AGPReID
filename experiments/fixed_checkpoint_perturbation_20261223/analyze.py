#!/usr/bin/env python3
"""Fixed-checkpoint feature perturbation diagnostics; no weights updated."""
import argparse, json, os, random, sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from fastreid.data.common import CommDataset
from fastreid.data.build import fast_batch_collator
from fastreid.data.transforms import build_transforms
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model

NAMES=('Baseline','GL','CM','CM-Matched')
def directions(glob,own,opp):
    gl=glob-own; cm=opp-own
    return {'Baseline':torch.zeros_like(gl),'GL':gl,'CM':cm,'CM-Matched':cm*(gl.norm(dim=1,keepdim=True)/(cm.norm(dim=1,keepdim=True)+1e-12))}

def triplet_stats(f,labels,paths,shift):
    dist=torch.cdist(f+shift.detach(),f,p=2)
    same=labels[:,None].eq(labels[None,:]); distinct=torch.tensor([[a!=b for b in paths] for a in paths],device=f.device,dtype=torch.bool)
    pos=same & distinct; neg=~same; valid=pos.any(1)&neg.any(1)
    if not valid.any(): raise ValueError('No valid positive/negative pairs')
    hp=dist[valid].masked_fill(~pos[valid],float('-inf')).max(1).values
    hn=dist[valid].masked_fill(~neg[valid],float('inf')).min(1).values
    return F.softplus(hp-hn).mean(), (hn-hp).mean(), int(valid.sum())

def backbone_state(ck,view):
    return {k[9:]:v for k,v in ck['clients'][view].items() if k.startswith('backbone.')}

def features(model,loader):
    result=[]
    with torch.no_grad():
        for batch in loader:
            im=(batch['images'].to(model.device)-model.pixel_mean)/model.pixel_std
            result.append(model.backbone(im).flatten(1).float().cpu())
    return torch.cat(result)

def loader_for(cfg,items,batch):
    ds=CommDataset(items,build_transforms(cfg,is_train=False),relabel=False)
    return DataLoader(ds,batch_size=batch,num_workers=2,collate_fn=fast_batch_collator)

def retrieval(query,gallery,q,g):
    gp=np.array([x[1] for x in gallery]); gc=np.array([x[2] for x in gallery]); gv=np.array([x[3] for x in gallery]); gn=np.array([os.path.basename(x[0]) for x in gallery]); out={}
    q=F.normalize(q,dim=1);g=F.normalize(g,dim=1)
    for view,target,key in [('Aerial','Ground','AG'),('Ground','Aerial','GA')]:
        ids=[i for i,x in enumerate(query) if x[3]==view]; aps=[]; ranks=[]
        for start in range(0,len(ids),128):
            indices=ids[start:start+128]; distances=(1-q[indices]@g.T).numpy()
            for i,d in zip(indices,distances):
                path,pid,cam,_=query[i]; keep=(gv==target)&(gn!=os.path.basename(path))&~((gp==pid)&(gc==cam)); ix=np.flatnonzero(keep); order=ix[np.argsort(d[ix])]; pos=np.flatnonzero(gp[order]==pid)
                if len(pos): aps.append(float((np.arange(1,len(pos)+1)/(pos+1)).mean())); ranks.append(int(pos[0]==0))
        out[key]={'mAP':float(np.mean(aps)) if aps else None,'rank1':float(np.mean(ranks)) if ranks else None,'valid_queries':len(aps),'total_queries':len(ids)}
    return out

def train_batches(items,view,n,seed):
    byid=defaultdict(list)
    for x in items:
        if x[3]==view: byid[x[1]].append(x)
    eligible=sorted(k for k,v in byid.items() if len({x[0] for x in v})>=4)
    rng=random.Random(seed);rng.shuffle(eligible)
    if len(eligible)<8*n:raise ValueError('Not enough identities')
    return [[x for pid in eligible[j*8:(j+1)*8] for x in rng.sample(byid[pid],4)] for j in range(n)]

def gradients(model,ck,cfg,train,view,n):
    records=[];other='Ground' if view=='Aerial' else 'Aerial';glob=ck['global_backbone']; own=backbone_state(ck,view);opp=backbone_state(ck,other)
    for items in train_batches(train,view,n,42):
        loader=loader_for(cfg,items,len(items)); batch=next(iter(loader)); im=(batch['images'].to(model.device)-model.pixel_mean)/model.pixel_std
        raw=[]
        for state in (glob,own,opp):
            model.backbone.load_state_dict(state)
            with torch.no_grad():raw.append(model.backbone(im).flatten(1).float())
        shifts=directions(*raw);model.backbone.load_state_dict(glob); model.zero_grad(set_to_none=True)
        f=model.backbone(im).flatten(1).float();labels=batch['targets'].to(model.device);paths=batch['img_paths']; grads={}; row={}
        for index,name in enumerate(NAMES):
            loss,margin,count=triplet_stats(f,labels,paths,shifts[name]); params=[p for p in model.backbone.parameters() if p.requires_grad]
            gs=torch.autograd.grad(loss,params,retain_graph=index<len(NAMES)-1,allow_unused=True)
            grads[name]=[None if x is None else x.detach().cpu() for x in gs]
            row[name]={'loss':float(loss.detach()),'hard_negative_minus_positive':float(margin.detach()),'valid_anchors':count,'grad_norm':float(sum((x.double().square().sum() for x in grads[name] if x is not None)).sqrt())}
        for name in NAMES:
            for ref in ('Baseline','GL'):
                dot=sum((a.double()*b.double()).sum() for a,b in zip(grads[name],grads[ref]) if a is not None and b is not None)
                denom=row[name]['grad_norm']*row[ref]['grad_norm'];row[name]['grad_cosine_to_'+ref]=float(dot/denom) if denom else None
        records.append(row);print('gradient batch',view,len(records),flush=True)
    return {'batches':records,'mean':{name:{k:float(np.mean([r[name][k] for r in records])) for k in records[0][name] if all(r[name][k] is not None for r in records)} for name in NAMES}}

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);p.add_argument('--batch-size',type=int,default=32);p.add_argument('--gradient-batches',type=int,default=4);a=p.parse_args()
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    ck=torch.load(a.checkpoint,map_location='cpu');s=ck['settings'];train,query,gallery=load_data(s);cfg=make_cfg(s,ck['clients']['Aerial']['heads.weight'].shape[0],False);model=build_model(cfg);model.eval()
    qloader=loader_for(cfg,query,a.batch_size);gloader=loader_for(cfg,gallery,a.batch_size)
    model.backbone.load_state_dict(ck['global_backbone']);qglobal=features(model,qloader);galleryvec=features(model,gloader)
    qown=torch.empty_like(qglobal);qopp=torch.empty_like(qglobal)
    for view in ('Aerial','Ground'):
        ix=[i for i,x in enumerate(query) if x[3]==view];items=[query[i] for i in ix]; loader=loader_for(cfg,items,a.batch_size);other='Ground' if view=='Aerial' else 'Aerial'
        model.backbone.load_state_dict(backbone_state(ck,view));qown[ix]=features(model,loader)
        model.backbone.load_state_dict(backbone_state(ck,other));qopp[ix]=features(model,loader)
        print('query feature extraction',view,len(ix),flush=True)
    ds=directions(qglobal,qown,qopp);retr={}
    for name in NAMES:
        retr[name]=retrieval(query,gallery,qglobal+ds[name],galleryvec);print('retrieval',name,json.dumps(retr[name]),flush=True)
    out={'checkpoint':a.checkpoint,'round':ck['round'],'protocol':{'training':'deterministic unaugmented training images, 8 distinct identities x 4 distinct images, per view, eval-mode global backbone; fixed detached directions; no weight update','loss':'softplus(hardest positive distance - hardest negative distance); distinct image positives, Euclidean unnormalized features','margin':'hardest negative minus hardest positive','gradient':'backbone gradient of perturbed triplet only, with gradients through both anchor and original candidate features','retrieval':'official test queries perturbed in raw feature space with models evaluated on same test image; normalized after shift; original global gallery; exclude same-camera positives and same image','gradient_batches_per_view':a.gradient_batches,'seed':42},'retrieval':retr,'training':{}}
    for view in ('Aerial','Ground'):out['training'][view]=gradients(model,ck,cfg,train,view,a.gradient_batches)
    Path(a.output).write_text(json.dumps(out,indent=2,allow_nan=False));print('saved',a.output,flush=True)
if __name__=='__main__':main()
