#!/usr/bin/env python3
"""Measure CARGO retrieval sensitivity to matched-norm parameter perturbations."""
import argparse
import json
import math
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import yaml
from fastreid.data.common import CommDataset
from fastreid.data.build import build_reid_train_loader
from fastreid.data.transforms import build_transforms
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from fastreid.utils.events import EventStorage
from tools.eval_camera_fl import extract
from tools.cargo_feature_space_analysis import protocol_rows, summarize_records


def norm(values):
    return math.sqrt(sum(float(v.double().square().sum()) for v in values.values()))


def cosine(a, b):
    return sum(float((a[k].double() * b[k].double()).sum()) for k in a) / (norm(a) * norm(b))


def sam_gradient(model, cfg, train, checkpoint, steps, seed):
    result = None
    sizes = checkpoint['sizes']
    for j, view in enumerate(('Aerial', 'Ground')):
        random.seed(seed+j); np.random.seed(seed+j); torch.manual_seed(seed+j); torch.cuda.manual_seed_all(seed+j)
        items = [x for x in train if x[3] == view]
        ds = CommDataset(items, build_transforms(cfg, is_train=True), relabel=True)
        model.load_state_dict(checkpoint['clients'][view])
        model.backbone.load_state_dict(checkpoint['global_backbone'])
        model.train()
        model.zero_grad(set_to_none=True)
        loader = iter(build_reid_train_loader(cfg, train_set=ds))
        with EventStorage() as storage:
            for step in range(steps):
                batch = next(loader)
                for key in ('images', 'targets', 'camids'):
                    batch[key] = batch[key].to(model.device)
                loss = sum(model(batch).values()) / steps
                if not torch.isfinite(loss): raise ValueError('Non-finite training loss')
                loss.backward(); storage.step()
                print('SAM gradient view={} batch={}/{} loss={:.5f}'.format(view, step+1, steps, loss.item()*steps), flush=True)
        grad = {k: p.grad.detach().cpu().float().clone() if p.grad is not None else torch.zeros_like(p, device='cpu', dtype=torch.float32)
                for k, p in model.backbone.named_parameters() if p.requires_grad}
        weight = sizes[view] / sum(sizes.values())
        if result is None: result = {k: v * weight for k,v in grad.items()}
        else:
            for k in result: result[k] += grad[k] * weight
        del grad, loader
    return result


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--config-file', required=True); args=parser.parse_args()
    cfg=yaml.safe_load(Path(args.config_file).read_text())
    out=Path(cfg['OUTPUT']); out.mkdir(parents=True, exist_ok=False)
    (out/'config.yml').write_text(Path(args.config_file).read_text())
    for case in cfg['CASES']:
        base=torch.load(case['BASE_CHECKPOINT'],map_location='cpu')
        checkpoint=torch.load(case['UPDATE_CHECKPOINT'],map_location='cpu')
        if checkpoint['round'] != base['round']+1: raise ValueError('Invalid reconstructed round')
        settings=dict(checkpoint['settings']); settings['DEVICE']='cuda:0'; settings['WORKERS']=cfg['WORKERS']
        train,query,gallery=load_data(settings)
        classes=next(iter(checkpoint['clients'].values()))['heads.weight'].shape[0]
        model_cfg=make_cfg(settings,classes,False)
        model=build_model(model_cfg)
        keys=[k for k,p in model.backbone.named_parameters() if p.requires_grad]
        ref=checkpoint['global_backbone']; old=base['global_backbone']
        clients={view:{k[len('backbone.'):]:v for k,v in checkpoint['clients'][view].items() if k.startswith('backbone.')} for view in ('Aerial','Ground')}
        directions={
          'fedavg':{k:ref[k].float()-old[k].float() for k in keys},
          'view_difference':{k:clients['Aerial'][k].float()-clients['Ground'][k].float() for k in keys}}
        print('Case {} estimating SAM direction'.format(case['NAME']),flush=True)
        directions['sam']=sam_gradient(model,model_cfg,train,checkpoint,cfg['SAM_BATCHES_PER_VIEW'],cfg['SEED'])
        generator=torch.Generator(device='cpu').manual_seed(cfg['SEED']+checkpoint['round'])
        directions['random']={k:torch.randn(ref[k].shape,generator=generator,dtype=torch.float32) for k in keys}
        norms={k:norm(v) for k,v in directions.items()}
        if min(norms.values())==0: raise ValueError('A direction has zero norm')
        cosines={a+'__'+b:cosine(directions[a],directions[b]) for i,a in enumerate(directions) for b in list(directions)[i+1:]}
        result={'case':case['NAME'],'base_round':base['round'],'reference_round':checkpoint['round'],
                'note':'One freshly reconstructed round; original training RNG/sampler not restored. Perturb trainable backbone parameters only. SAM is sample-weighted mean gradient of CE+Triplet over fixed batches from each view, with local heads and global backbone.',
                'direction_norms':norms,'direction_cosines':cosines,'settings':cfg,'variants':{}}
        variants=[('reference',None,0.,0)] + [(name,name,rho,sign) for rho in cfg['RADII'] for name in ('sam','random','fedavg','view_difference') for sign in (1,-1)]
        for label,direction,rho,sign in variants:
            key='reference' if direction is None else '{}_rho{}_{}'.format(label,rho,'plus' if sign>0 else 'minus')
            print('{} {}'.format(case['NAME'],key),flush=True)
            state=dict(ref)
            if direction:
                scale=sign*rho/norms[direction]
                for k in keys: state[k]=ref[k]+directions[direction][k]*scale
                actual=math.sqrt(sum(float((state[k].double()-ref[k].double()).square().sum()) for k in keys))
                if abs(actual-rho)>max(1e-5,rho*1e-3): raise ValueError('Norm mismatch {}'.format(actual))
            else: actual=0.
            model.backbone.load_state_dict(state); model.eval(); del state
            q=extract(model,model_cfg,query,cfg['BATCH_SIZE']); g=extract(model,model_cfg,gallery,cfg['BATCH_SIZE'])
            protocols={}
            for qv,gv,name in [('Aerial','Aerial','AA'),('Ground','Ground','GG'),('Aerial','Ground','AG'),('Ground','Aerial','GA')]:
                protocols[name]=summarize_records(protocol_rows(query,q,gallery,g,qv,gv,model.device))
            for name,pair in [('Same_macro',('AA','GG')),('Cross_macro',('AG','GA'))]:
                protocols[name]={m:sum(protocols[p][m]['mean'] for p in pair)/2 for m in ('mAP','rank1','rank1_margin','mean_pos','hard_neg')}
            result['variants'][key]={'actual_norm':actual,'protocols':protocols}
            target=out/(case['NAME']+'.json'); tmp=target.with_suffix('.tmp'); tmp.write_text(json.dumps(result,indent=2,allow_nan=False)); tmp.replace(target)
            print('done {} same_mAP={:.5f} cross_mAP={:.5f}'.format(key,protocols['Same_macro']['mAP'],protocols['Cross_macro']['mAP']),flush=True)
        del model,directions,base,checkpoint
    print('All cases complete',flush=True)

if __name__=='__main__': main()
