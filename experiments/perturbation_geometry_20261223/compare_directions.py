#!/usr/bin/env python3
"""Compare paired feature perturbations on identical images and checkpoints."""
import argparse,json,random,sys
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


def stats(arr):
    arr=np.asarray(arr,dtype=np.float64)
    return {'mean':float(arr.mean()),'median':float(np.median(arr)),'std':float(arr.std()),'q05':float(np.quantile(arr,.05)),'q95':float(np.quantile(arr,.95))}


def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);p.add_argument('--per-view',type=int,default=1000);p.add_argument('--seed',type=int,default=42);a=p.parse_args();out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    paths={'cross':'experiments/cross_model_feature_20261222/cargo_cross_model_feature_alpha1_seed42_60rounds_output/round_{}.pth','global_local':'experiments/global_local_feature_20261222/cargo_global_local_feature_alpha1_seed42_60rounds_output/round_{}.pth'}
    for trajectory in ('cross','global_local'):
        for r in (20,40,60):
            dest=out/('{}_round{}.json'.format(trajectory,r))
            if dest.exists():print('skip',dest,flush=True);continue
            ck=torch.load(paths[trajectory].format(r),map_location='cpu');s=ck['settings'];data,_,_=load_data(s)
            cfg=make_cfg(s,ck['clients']['Aerial']['heads.weight'].shape[0],False);cfg.defrost();cfg.DATALOADER.NUM_WORKERS=0;cfg.freeze()
            model=build_model(cfg);model.eval(); results={}
            for view in ('Aerial','Ground'):
                other='Ground' if view=='Aerial' else 'Aerial';random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
                pool=[z for z in data if z[3]==view];indices=np.random.RandomState(a.seed+(0 if view=='Aerial' else 1)).choice(len(pool),size=min(a.per_view,len(pool)),replace=False);items=[pool[i] for i in indices]
                ds=CommDataset(items,build_transforms(cfg,is_train=True),relabel=False);loader=DataLoader(ds,batch_size=64,num_workers=0,collate_fn=fast_batch_collator)
                glob=[];own=[];opp=[]
                for tag,sd,arr in [('global',ck['global_backbone'],glob),('own',{k[9:]:v for k,v in ck['clients'][view].items() if k.startswith('backbone.')},own),('opposite',{k[9:]:v for k,v in ck['clients'][other].items() if k.startswith('backbone.')},opp)]:
                    # Reset augmentation RNG: every model sees exactly the same augmented images.
                    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed);model.backbone.load_state_dict(sd)
                    with torch.no_grad():
                        for b in loader:
                            im=b['images'].to(model.device);im=(im-model.pixel_mean)/model.pixel_std;arr.append(model.backbone(im).flatten(1).float().cpu())
                glob=torch.cat(glob);own=torch.cat(own);opp=torch.cat(opp);gl=glob-own;cross=opp-own
                ng=gl.norm(dim=1);nc=cross.norm(dim=1);base=own.norm(dim=1);valid=(ng>1e-10)&(nc>1e-10);cos=F.cosine_similarity(gl[valid],cross[valid],dim=1); w=ck['sizes'][other]/sum(ck['sizes'].values());residual=(gl-w*cross).norm(dim=1)
                results[view]={'images':len(items),'unique_ids':len({z[1] for z in items}),'other_client_aggregation_weight':w,'global_local_norm':stats(ng.numpy()),'cross_model_norm':stats(nc.numpy()),'norm_ratio_cross_over_global_local':stats((nc[valid]/ng[valid]).numpy()),'cosine':stats(cos.numpy()),'cosine_positive_fraction':float((cos>0).float().mean()),'global_local_norm_over_own_feature':stats((ng/base).numpy()),'cross_model_norm_over_own_feature':stats((nc/base).numpy()),'weighted_cross_residual_norm':stats(residual.numpy()),'valid_pairs':int(valid.sum())}
                print(trajectory,r,view,json.dumps(results[view]),flush=True)
            dest.write_text(json.dumps({'trajectory':trajectory,'checkpoint_round':r,'checkpoint':paths[trajectory].format(r),'protocol':{'images':'random training images per view without replacement, same images across models and checkpoints','augmentation':'identical seeded training augmentation replay for the three frozen eval backbones','space':'raw unnormalized backbone output; no model weights updated','interpretation':'checkpoint round t represents state before round t+1, not mid-round local evolution','seed':a.seed,'per_view':a.per_view},'clients':results},indent=2,allow_nan=False));print('done',dest,flush=True)
if __name__=='__main__':main()
