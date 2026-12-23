#!/usr/bin/env python3
"""Paired Oracle SAM perturbation diagnostics on a saved global checkpoint."""
import argparse, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.federated.view_sam import make_oracle_loader, oracle_loss, perturb_parameters, restore_parameters
from fastreid.data.common import CommDataset
from fastreid.data.build import build_reid_train_loader
from fastreid.data.transforms import build_transforms
from fastreid.modeling import build_model
from fastreid.utils.events import EventStorage
from tools.eval_camera_fl import extract


def batch_on_device(b, dev):
    return {k: v.to(dev) if k in ('images','targets','camids') else v for k,v in b.items()}

def local_loss(model, batch):
    b=dict(batch); b['images']=batch['images'].clone()
    return sum(model(b).values())

def grads(loss, params):
    gs=torch.autograd.grad(loss, list(params.values()), allow_unused=True)
    return {k:g.detach() for (k,_),g in zip(params.items(),gs) if g is not None}

def cosine(a,b):
    keys=set(a)&set(b)
    dot=sum((a[k].double()*b[k].double()).sum() for k in keys)
    na=sum(a[k].double().square().sum() for k in keys).sqrt()
    nb=sum(b[k].double().square().sum() for k in keys).sqrt()
    return float(dot/(na*nb)) if na.item() and nb.item() else None

def probe(x, labels, views, tr, te, seed):
    sc=StandardScaler().fit(x[tr]); clf=LogisticRegression(C=1., class_weight='balanced', solver='liblinear', max_iter=300, random_state=seed)
    clf.fit(sc.transform(x[tr]), views[tr]); pred=clf.predict(sc.transform(x[te]))
    return {'accuracy':float(accuracy_score(views[te],pred)), 'balanced_accuracy':float(balanced_accuracy_score(views[te],pred))}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',required=True); ap.add_argument('--output',required=True); ap.add_argument('--pairs',type=int,default=4); ap.add_argument('--probe-per-view',type=int,default=1000); ap.add_argument('--seed',type=int,default=42); args=ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    ck=torch.load(args.checkpoint,map_location='cpu'); s=dict(ck['settings']); train,query,gallery=load_data(s)
    unique={x[0]:x for x in query+gallery}; rs=random.Random(args.seed); probe_items=[]
    for view in ('Aerial','Ground'):
        group=[x for x in unique.values() if x[3]==view]; probe_items.extend(rs.sample(group,min(len(group),args.probe_per_view)))
    labels=np.array([x[1] for x in probe_items]); views=np.array([int(x[3]=='Aerial') for x in probe_items]); tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.3,random_state=args.seed).split(labels,groups=labels))
    assert len(set(views[tr]))==2 and len(set(views[te]))==2
    out={'checkpoint':args.checkpoint,'round':ck['round'],'seed':args.seed,'rho':s['SAM_RHO'],'pairs_per_client':args.pairs,'protocol':{'loss_data':'training split, freshly sampled batches; same oracle batch defines and measures perturbation; heldout oracle batch independently sampled','local_loss':'CE+triplet with saved local head and global backbone; train mode, paired RNG','probe':'official test query+gallery unique images, sampled up to 1000 per view, ID-disjoint 70/30 split, independent linear probe fit per condition','probe_images':len(probe_items),'probe_train_ids':len(set(labels[tr])),'probe_test_ids':len(set(labels[te]))},'clients':{}}
    for name in ('Aerial','Ground'):
        local=[x for x in train if x[3]==name]; num=ck['clients'][name]['heads.weight'].shape[0]; cfg=make_cfg(s,num,False); model=build_model(cfg); model.load_state_dict(ck['clients'][name]); model.backbone.load_state_dict(ck['global_backbone']); model.train()
        local_ds=CommDataset(local,build_transforms(cfg,is_train=True),relabel=True); local_iter=iter(build_reid_train_loader(cfg,train_set=local_ds)); oracle_iter=iter(make_oracle_loader(cfg,train,s['ORACLE_IDENTITIES'],s['ORACLE_IMAGES_PER_VIEW'],s['DATASET']))
        params={'backbone.'+k:v for k,v in model.backbone.named_parameters() if v.requires_grad}; rows=[]
        with EventStorage():
            for i in range(args.pairs):
                ob=next(oracle_iter); hb=next(oracle_iter); lb=batch_on_device(next(local_iter),model.device)
                model.train(); state=torch.get_rng_state(); cuda=torch.cuda.get_rng_state(); buffers={k:v.detach().clone() for k,v in model.named_buffers()}
                og=oracle_loss(model,ob); direction=grads(og,params)
                with torch.no_grad():
                    for k,v in model.named_buffers(): v.copy_(buffers[k])
                torch.set_rng_state(state); torch.cuda.set_rng_state(cuda)
                loss=local_loss(model,lb); lg=grads(loss,params); sim=cosine(direction,lg); before=float(loss.detach()); before_o=float(og.detach()); del loss,lg,og
                with torch.no_grad():
                    for k,v in model.named_buffers(): v.copy_(buffers[k])
                torch.set_rng_state(state); torch.cuda.set_rng_state(cuda)
                held_before=float(oracle_loss(model,hb).detach())
                with torch.no_grad():
                    for k,v in model.named_buffers(): v.copy_(buffers[k])
                saved=perturb_parameters(params,direction,float(s['SAM_RHO']))
                torch.set_rng_state(state); torch.cuda.set_rng_state(cuda)
                after_o=float(oracle_loss(model,ob).detach())
                with torch.no_grad():
                    for k,v in model.named_buffers(): v.copy_(buffers[k])
                torch.set_rng_state(state); torch.cuda.set_rng_state(cuda)
                held_after=float(oracle_loss(model,hb).detach())
                with torch.no_grad():
                    for k,v in model.named_buffers(): v.copy_(buffers[k])
                torch.set_rng_state(state); torch.cuda.set_rng_state(cuda)
                after=float(local_loss(model,lb).detach())
                with torch.no_grad():
                    for k,v in model.named_buffers(): v.copy_(buffers[k])
                row={'oracle_before':before_o,'oracle_after':after_o,'heldout_oracle_before':held_before,'heldout_oracle_after':held_after,'local_before':before,'local_after':after,'gradient_cosine':sim}
                rows.append(row); print(name,i,json.dumps(row),flush=True)
                if i==0:
                    model.eval(); x1=extract(model,cfg,probe_items,64).numpy(); restore_parameters(params,saved); x0=extract(model,cfg,probe_items,64).numpy()
                    probe_result={'before':probe(x0,labels,views,tr,te,args.seed),'after':probe(x1,labels,views,tr,te,args.seed),'perturbation':'first training oracle batch for this client; independent probe fitted for each representation'}
                else: restore_parameters(params,saved)
                del saved,direction
        out['clients'][name]={'pairs':rows,'view_probe':probe_result}; print('probe',name,probe_result,flush=True)
        del model,local_iter,oracle_iter
    Path(args.output).write_text(json.dumps(out,indent=2,allow_nan=False)); print('Wrote',args.output,flush=True)
if __name__=='__main__': main()
