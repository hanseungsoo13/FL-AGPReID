#!/usr/bin/env python3
"""One-round coordinate-sign beta ablations with per-layer norm controls."""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
import yaml
from tools.cargo_update_decomposition import split_update, layer_name
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.eval_camera_fl import extract
from tools.eval_camera_fl_fast import compute


def intervention(a, b, wa, wb, beta, mode, scale):
    same, opposite, neutral = split_update(a, b, wa, wb)
    if mode == 'scale_control': return (same + opposite + neutral) * scale
    update = same + beta * opposite + neutral
    return update * scale if mode == 'norm_matched' else update


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config-file',required=True);args=ap.parse_args()
    cfg=yaml.safe_load(Path(args.config_file).read_text())
    old=torch.load(cfg['BASE_CHECKPOINT'],map_location='cpu');new=torch.load(cfg['UPDATE_CHECKPOINT'],map_location='cpu')
    if new['round'] != old['round']+1 or set(new['clients']) != {'Aerial','Ground'}: raise ValueError('Unexpected checkpoints')
    b=old['global_backbone']; post=new['global_backbone']; sz=new['sizes']; wa=sz['Aerial']/sum(sz.values());wb=sz['Ground']/sum(sz.values())
    clients={n:{k[len('backbone.'):]:v for k,v in new['clients'][n].items() if k.startswith('backbone.')} for n in ('Aerial','Ground')}
    stat=defaultdict(lambda:[0.,0.,0.,0.,0.,0.]);max_error=0.
    for k,x in b.items():
        if not x.is_floating_point(): continue
        a=clients['Aerial'][k].float()-x.float();g=clients['Ground'][k].float()-x.float();same,conf,neutral=split_update(a,g,wa,wb)
        total=same+conf+neutral;max_error=max(max_error,float((x.float()+total-post[k].float()).abs().max()))
        row=stat[layer_name(k)]
        for i,v in enumerate((same,conf,neutral)):row[i]+=float((v.double()**2).sum())
        row[3]+=float((a.double()*g.double()).sum());row[4]+=float((a.double()**2).sum());row[5]+=float((g.double()**2).sum())
    if max_error>2e-6:raise ValueError('FedAvg reconstruction error {}'.format(max_error))
    bets=[float(v) for v in cfg['BETAS']]
    layer_summary={}
    for k,(ss,cc,nn,dot,aa,gg) in stat.items():
        original=math.sqrt(ss+cc+nn);layer_summary[k]={'fedavg_norm':original,'same_norm':math.sqrt(ss),'conflict_norm':math.sqrt(cc),'neutral_norm':math.sqrt(nn),'cosine':dot/math.sqrt(aa*gg) if aa and gg else None,'beta_norms':{str(beta):math.sqrt(ss+beta*beta*cc+nn) for beta in bets}}
    s=dict(new['settings']);s['DEVICE']=cfg['DEVICE'];_,query,gallery=load_data(s)
    cls=next(iter(new['clients'].values()))['heads.weight'].shape[0];mcfg=make_cfg(s,cls,False);model=build_model(mcfg);model.eval()
    output=Path(cfg['OUTPUT']);output.mkdir(parents=True,exist_ok=True)
    settings={'base_round':old['round'],'resumed_round':new['round'],'weights':{'Aerial':wa,'Ground':wb},'layers':layer_summary,'max_aggregation_error':max_error,'note':'Fresh resumed round without saved RNG/sampler state. Sign-partitioned weighted residual is not a direct measure of view-generalizable information. Norm control is per backbone block or named stem/norm group.'}
    (output/'metadata.json').write_text(json.dumps(settings,indent=2,allow_nan=False))
    jobs=[('base',None,'base')]+[(f'beta_{beta:g}_{mode}',beta,mode) for beta in bets for mode in (['raw'] if beta==1 else ['raw','norm_matched','scale_control'])]
    for name,beta,mode in jobs:
        dest=output/(name+'.json')
        if dest.exists(): print('Skip',name,flush=True);continue
        state={}; errors=[]
        for k,x in b.items():
            if not x.is_floating_point() or mode=='base':state[k]=x;continue
            if beta==1 and mode=='raw': state[k]=post[k];continue
            layer=layer_summary[layer_name(k)];oldnorm=layer['fedavg_norm'];mixed=layer['beta_norms'][str(beta)]
            if mode=='norm_matched':
                if mixed==0 and oldnorm>0:raise ValueError('Cannot norm-match zero update in '+layer_name(k))
                scale=oldnorm/mixed if mixed else 1.
            elif mode=='scale_control':
                if oldnorm==0 and mixed>0:raise ValueError('Cannot scale zero FedAvg direction')
                scale=mixed/oldnorm if oldnorm else 1.
            else:scale=1.
            a=clients['Aerial'][k].float()-x.float();g=clients['Ground'][k].float()-x.float()
            state[k]=x+intervention(a,g,wa,wb,beta,mode,scale)
        print('Evaluating',name,flush=True);model.backbone.load_state_dict(state);del state
        q=extract(model,mcfg,query,cfg['BATCH_SIZE']).numpy();g=extract(model,mcfg,gallery,cfg['BATCH_SIZE']).numpy()
        r=compute(query,gallery,q,g,s['DATASET'],cfg['SCORE_BATCH_SIZE'])
        dest.write_text(json.dumps({'name':name,'beta':beta,'mode':mode,'retrieval':r},indent=2,allow_nan=False))
        print('Complete',name,r['overall']['mAP'],flush=True)

if __name__=='__main__':main()
