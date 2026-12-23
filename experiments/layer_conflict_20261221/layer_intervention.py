#!/usr/bin/env python3
"""Apply norm-matched, block-selective conflict amplification to saved updates."""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.cargo_update_decomposition import split_update, layer_name


def selected_blocks(group):
    return {'early':set(range(4)),'middle':set(range(4,8)),'late':set(range(8,12)),'all':set(range(12))}[group]


def build_intervention(base,post,a_state,b_state,wa,wb,group,beta=2.):
    wanted={'blocks.{}'.format(i) for i in selected_blocks(group)}
    sums=defaultdict(lambda:[0.,0.])
    for key,x in base.items():
        layer=layer_name(key)
        if layer not in wanted or not x.is_floating_point(): continue
        a=a_state[key].float()-x.float(); b=b_state[key].float()-x.float()
        same,conf,neutral=split_update(a,b,wa,wb)
        original=same+conf+neutral; amplified=original+(beta-1.)*conf
        sums[layer][0]+=float((original.double()**2).sum()); sums[layer][1]+=float((amplified.double()**2).sum())
    scales={}
    for layer,(old,new) in sums.items():
        if new==0 and old>0: raise ValueError('Cannot normalize zero update: '+layer)
        scales[layer]=math.sqrt(old/new) if new else 1.
    state=dict(post)
    for key,x in base.items():
        layer=layer_name(key)
        if layer not in wanted or not x.is_floating_point(): continue
        a=a_state[key].float()-x.float(); b=b_state[key].float()-x.float()
        same,conf,neutral=split_update(a,b,wa,wb)
        state[key]=(x.float()+scales[layer]*(same+beta*conf+neutral)).to(x.dtype)
    measured=defaultdict(lambda:0.)
    for key,x in base.items():
        layer=layer_name(key)
        if layer in wanted and x.is_floating_point(): measured[layer]+=float(((state[key].double()-x.double())**2).sum())
    errors=[abs(math.sqrt(measured[k])-math.sqrt(old))/math.sqrt(old) for k,(old,_) in sums.items() if old]
    return state,{'scales':scales,'max_relative_norm_error':max(errors) if errors else 0.}


def main():
    import yaml
    from fastreid.federated.data import load_data
    from fastreid.federated.training import make_cfg
    from fastreid.modeling import build_model
    from tools.eval_camera_fl import extract
    from tools.eval_camera_fl_fast import compute
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--output',required=True);args=ap.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text());old=torch.load(cfg['BASE_CHECKPOINT'],map_location='cpu');new=torch.load(cfg['UPDATE_CHECKPOINT'],map_location='cpu')
    if new['round'] != old['round']+1 or set(new['clients']) != {'Aerial','Ground'}: raise ValueError('Invalid checkpoint pair')
    base=old['global_backbone'];post=new['global_backbone']; sizes=new['sizes'];wa=sizes['Aerial']/sum(sizes.values());wb=sizes['Ground']/sum(sizes.values())
    clients={n:{k[len('backbone.'):]:v for k,v in new['clients'][n].items() if k.startswith('backbone.')} for n in ('Aerial','Ground')}
    error=0.
    for k,x in base.items():
        if x.is_floating_point():
            a=clients['Aerial'][k].float()-x.float();b=clients['Ground'][k].float()-x.float()
            error=max(error,float((x.float()+wa*a+wb*b-post[k].float()).abs().max()))
    if error>2e-6: raise ValueError('FedAvg reconstruction mismatch {}'.format(error))
    s=dict(new['settings']);s['DEVICE']=cfg['DEVICE'];_,qset,gset=load_data(s)
    cls=next(iter(new['clients'].values()))['heads.weight'].shape[0];mcfg=make_cfg(s,cls,False);model=build_model(mcfg);model.eval()
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    for group in ('early','middle','late','all'):
        dest=output/(group+'.json')
        if dest.exists():print('Skip',dest,flush=True);continue
        state,meta=build_intervention(base,post,clients['Aerial'],clients['Ground'],wa,wb,group)
        if meta['max_relative_norm_error']>1e-3:raise ValueError('Norm mismatch {}'.format(meta))
        print('Evaluating',group,'norm_error',meta['max_relative_norm_error'],flush=True)
        model.backbone.load_state_dict(state);del state
        q=extract(model,mcfg,qset,cfg['BATCH_SIZE']).numpy();g=extract(model,mcfg,gset,cfg['BATCH_SIZE']).numpy()
        result=compute(qset,gset,q,g,s['DATASET'],cfg['SCORE_BATCH_SIZE'])
        dest.write_text(json.dumps({'group':group,'base_round':old['round'],'update_round':new['round'],'beta':2,'max_aggregation_error':error,'norm_verification':meta,'retrieval':result},indent=2,allow_nan=False))
        print('Completed',group,'overall',result['overall']['mAP'],flush=True)

if __name__=='__main__':main()
