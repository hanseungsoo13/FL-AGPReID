#!/usr/bin/env python3
"""Measure prototype drift across saved resumed local updates."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.eval_camera_fl import extract
from experiments.prototype_structure_20261221.analyze_prototypes import unit

def main():
 p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);args=p.parse_args();out=Path(args.output_dir)
 for method in ('baseline','prototype'):
  for r in (20,40):
   dst=out/('{}_round{}_local_drift.json'.format(method,r))
   if dst.exists():continue
   cache=np.load(str(out/('{}_round{}_features.npz'.format(method,r))));x=cache['features'];ids=cache['ids'];views=cache['views'];paths=cache['paths'];
   cp=('logs/cargo_update_analysis_20261221/{}_round21/round_21.pth'.format(method) if r==20 else 'logs/cargo_beta_analysis_20261221/{}_round41/round_41.pth'.format(method)); ck=torch.load(cp,map_location='cpu');s=ck['settings'];res={'method':method,'base_round':r,'update_checkpoint':cp,'note':'freshly resumed next round; original training sampler/RNG not restored; prototypes use official test images, label correspondence is diagnostic','clients':{}}
   for view in ('Aerial','Ground'):
    print('extract local',method,r,view,flush=True); client=ck['clients'][view];cls=client['heads.weight'].shape[0];cfg=make_cfg(s,cls,False);model=build_model(cfg);model.load_state_dict(client);model.eval();idx=np.flatnonzero(views==view);items=[(str(paths[i]),int(ids[i]),0,view) for i in idx];after=extract(model,cfg,items,64).numpy();del model
    own=ids[idx]; other='Ground' if view=='Aerial' else 'Aerial'; common=np.intersect1d(np.unique(own),np.unique(ids[views==other])); beforep=[];afterp=[];otherp=[]
    for pid in common:
     mask=own==pid; beforep.append(x[idx[mask]].mean(0));afterp.append(after[mask].mean(0));otherp.append(x[(ids==pid)&(views==other)].mean(0))
    b=np.asarray(beforep);a=np.asarray(afterp);o=unit(np.asarray(otherp)); bu=unit(b);au=unit(a); sb=bu@o.T;sa=au@o.T; n=len(common); diagb=np.diag(sb).copy();diaga=np.diag(sa).copy();np.fill_diagonal(sb,-np.inf);np.fill_diagonal(sa,-np.inf);mb=diagb-sb.max(1);ma=diaga-sa.max(1)
    res['clients'][view]={'shared_ids':int(n),'prototype_drift_l2':float(np.linalg.norm(a-b,axis=1).mean()),'prototype_cosine_drift':float((1-(bu*au).sum(1)).mean()),'cross_view_hard_margin_before':float(mb.mean()),'cross_view_hard_margin_after':float(ma.mean()),'margin_delta':float((ma-mb).mean()),'margin_improved_fraction':float((ma>mb).mean())}
    print(view,res['clients'][view],flush=True)
   dst.write_text(json.dumps(res,indent=2,allow_nan=False));print('done',dst,flush=True)
if __name__=='__main__':main()
