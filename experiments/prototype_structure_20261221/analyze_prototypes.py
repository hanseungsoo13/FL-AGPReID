#!/usr/bin/env python3
"""Analyze paired view-specific prototypes on official CARGO test IDs."""
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.eval_camera_fl import extract


def unit(x):
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    if (norm < 1e-12).any(): raise ValueError('Zero-norm prototype')
    return x/norm

def retrieval(a,g):
    a,g=unit(a),unit(g); sim=a@g.T; n=len(a)
    ranks=(sim>np.diag(sim)[:,None]).sum(1)+1
    return {'rank1':float((ranks==1).mean()),'mAP':float((1/ranks).mean()),'identities':n}

def all_retrieval(a,g):
    return {'AG':retrieval(a,g),'GA':retrieval(g,a)}

def metrics(items,x,seed=42):
    ids=np.asarray([i[1] for i in items]); v=np.asarray([i[3] for i in items]); x=np.asarray(x,dtype=np.float32)
    shared=np.intersect1d(np.unique(ids[v=='Aerial']),np.unique(ids[v=='Ground']));
    if len(shared)<10: raise ValueError('Insufficient shared IDs')
    pa=[]; pg=[]; va=[]; vg=[]; ca=[]; cg=[]
    for pid in shared:
        aa=x[(ids==pid)&(v=='Aerial')]; gg=x[(ids==pid)&(v=='Ground')]; ma=aa.mean(0); mg=gg.mean(0)
        pa.append(ma); pg.append(mg); ca.append(len(aa)); cg.append(len(gg))
        va.append(float(((aa-ma)**2).sum(1).mean())); vg.append(float(((gg-mg)**2).sum(1).mean()))
    pa=np.asarray(pa); pg=np.asarray(pg); ua=unit(pa); ug=unit(pg); n=len(shared); sim=ua@ug.T; diag=np.diag(sim); neg=sim.copy();np.fill_diagonal(neg,-np.inf)
    iu=np.triu_indices(n,1); ra=ua@ua.T; rg=ug@ug.T
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.3,random_state=seed).split(shared,groups=shared))
    z=np.concatenate([ua,ug]); y=np.r_[np.zeros(n,dtype=int),np.ones(n,dtype=int)]; idxtr=np.r_[tr,tr+n];idxte=np.r_[te,te+n]
    scaler=StandardScaler().fit(z[idxtr]); clf=LogisticRegression(C=1,class_weight='balanced',solver='liblinear',max_iter=300,random_state=seed).fit(scaler.transform(z[idxtr]),y[idxtr]); pred=clf.predict(scaler.transform(z[idxte]))
    # Estimate every transformation on train IDs only and rank among test IDs.
    a_tr,g_tr=pa[tr],pg[tr]; a_te,g_te=pa[te],pg[te]; mean_a=a_tr.mean(0);mean_g=g_tr.mean(0)
    fit_ag=Ridge(alpha=10.,fit_intercept=True).fit(a_tr,g_tr);fit_ga=Ridge(alpha=10.,fit_intercept=True).fit(g_tr,a_tr)
    conditions={'original':all_retrieval(a_te,g_te),'view_centered':all_retrieval(a_te-mean_a,g_te-mean_g),'ridge_alignment':{'AG':retrieval(fit_ag.predict(a_te),g_te),'GA':retrieval(fit_ga.predict(g_te),a_te)}}
    return {'shared_ids':int(n),'samples':len(items),'mean_images_per_id':{'Aerial':float(np.mean(ca)),'Ground':float(np.mean(cg))},'same_id_cosine_distance':float((1-diag).mean()),'hard_negative_cosine_distance':{'AG':float((1-np.max(neg,axis=1)).mean()),'GA':float((1-np.max(neg,axis=0)).mean())},'hard_margin':{'AG':float((diag-np.max(neg,axis=1)).mean()),'GA':float((diag-np.max(neg,axis=0)).mean())},'retrieval_all_shared':all_retrieval(pa,pg),'within_id_variance_squared_l2':{'Aerial':float(np.mean(va)),'Ground':float(np.mean(vg))},'relation':{'pearson_off_diagonal':float(np.corrcoef(ra[iu],rg[iu])[0,1]),'spearman_off_diagonal':float(spearmanr(ra[iu],rg[iu]).correlation)},'view_probe':{'accuracy':float(accuracy_score(y[idxte],pred)),'balanced_accuracy':float(balanced_accuracy_score(y[idxte],pred))},'oracle_alignment':{'train_ids':len(tr),'test_ids':len(te),'ridge_alpha':10.0,'conditions':conditions}}

def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);p.add_argument('--batch-size',type=int,default=64);args=p.parse_args(); out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    for method in ('baseline','prototype'):
        for r in (20,40,60):
            target=out/('{}_round{}.json'.format(method,r)); cache=out/('{}_round{}_features.npz'.format(method,r))
            if target.exists():print('skip',target,flush=True);continue
            ckpt='experiments/view_methods_20261220/cargo_{}_60rounds_20261220_output/round_{}.pth'.format(method,r); c=torch.load(ckpt,map_location='cpu');s=c['settings'];_,q,g=load_data(s)
            items=list({item[0]:item for item in q+g}.values()); cls=next(iter(c['clients'].values()))['heads.weight'].shape[0];cfg=make_cfg(s,cls,False);model=build_model(cfg);model.backbone.load_state_dict(c['global_backbone']);model.eval()
            print('extract',method,r,'images',len(items),flush=True);x=extract(model,cfg,items,args.batch_size).numpy();np.savez_compressed(str(cache),features=x,ids=np.array([i[1] for i in items]),views=np.array([i[3] for i in items]),paths=np.array([i[0] for i in items])); del model,c
            print('analyze',method,r,flush=True); result={'method':method,'round':r,'checkpoint':ckpt,'protocol':{'data':'official test unique query+gallery images','features':'L2-normalized individual backbone embeddings; mean per ID/view, then L2 normalize for cosine','ids':'only IDs with both views','probe':'paired prototypes, identity-disjoint 70/30 train/test split, seed 42','alignment':'train means/ridge on train IDs; evaluate held-out IDs only; ridge alpha=10','variance':'mean squared Euclidean distance to each ID/view mean; identity weighted','caveat':'label correspondence used for oracle analysis; alignment is fitted after training'},'metrics':metrics(items,x)}
            target.write_text(json.dumps(result,indent=2,allow_nan=False)); print('done',target,flush=True)
if __name__=='__main__':main()
