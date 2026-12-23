#!/usr/bin/env python3
"""CARGO FedAvg round-20 blockwise parameter-mixing intervention."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import yaml
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.eval_camera_fl import extract
from tools.cargo_feature_space_analysis import protocol_rows, summarize_records


def mix_state(global_state, aerial, ground, indices, alpha):
    if not 0 <= alpha <= 1: raise ValueError('alpha must be between 0 and 1')
    result = dict(global_state)
    for key, x in global_state.items():
        parts=key.split('.')
        if len(parts)>2 and parts[0]=='blocks' and parts[1].isdigit() and int(parts[1]) in indices:
            if not x.is_floating_point(): raise ValueError('Non-floating block tensor: '+key)
            result[key]=(aerial[key].float()*alpha+ground[key].float()*(1-alpha)).to(x.dtype)
    return result


def bootstrap(base,current,protos,metric,draws,seed):
    rng=np.random.RandomState(seed);arrays=[]
    for p in protos:
        b={r['key']:r[metric] for r in base[p]};c={r['key']:r[metric] for r in current[p]}
        if set(b)!=set(c):raise ValueError('Query mismatch in '+p)
        arrays.append(np.array([c[k]-b[k] for k in sorted(b)]))
    dist=np.zeros(draws)
    for a in arrays: dist+=a[rng.randint(len(a),size=(draws,len(a)))].mean(1)/len(arrays)
    return {'mean_delta':float(np.mean([a.mean() for a in arrays])), 'ci95':[float(np.percentile(dist,2.5)),float(np.percentile(dist,97.5))], 'protocol_counts':[len(a) for a in arrays]}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config-file',required=True);args=ap.parse_args()
    cfg=yaml.safe_load(Path(args.config_file).read_text());out=Path(cfg['OUTPUT']);out.mkdir(parents=True,exist_ok=False)
    (out/'config.yml').write_text(Path(args.config_file).read_text())
    c=torch.load(cfg['CHECKPOINT'],map_location='cpu');assert c['round']==20 and set(c['clients'])=={'Aerial','Ground'}
    b=c['global_backbone'];client={n:{k[len('backbone.'):]:v for k,v in c['clients'][n].items() if k.startswith('backbone.')} for n in ('Aerial','Ground')}
    if any(set(client[n])!=set(b) for n in client):raise ValueError('Local/global backbone keys differ')
    w=c['sizes']['Aerial']/sum(c['sizes'].values());maxerr=0.
    for k,v in b.items():
        if v.is_floating_point(): maxerr=max(maxerr,float((v.float()-(w*client['Aerial'][k].float()+(1-w)*client['Ground'][k].float())).abs().max()))
        elif not (torch.equal(v,client['Aerial'][k]) and torch.equal(v,client['Ground'][k])):raise ValueError('Mismatched integer buffers')
    if maxerr>2e-6:raise ValueError('Saved global does not match local weighted average: {}'.format(maxerr))
    print('Checkpoint round={} weights aerial={:.6f} ground={:.6f} max_error={:.3g}'.format(c['round'],w,1-w,maxerr),flush=True)
    s=dict(c['settings']);s['DEVICE']=cfg['DEVICE'];s['WORKERS']=cfg['WORKERS'];_,q,g=load_data(s)
    mc=make_cfg(s,c['clients']['Aerial']['heads.weight'].shape[0],False);model=build_model(mc);model.eval()
    result={'checkpoint':cfg['CHECKPOINT'],'round':20,'client_weights':{'Aerial':w,'Ground':1-w},'aggregation_max_abs_error':maxerr,
            'protocol':'official CARGO query/gallery; exclude duplicate image and same-camera positives; only selected transformer blocks replaced; no retraining',
            'cross_margin':'nearest positive cosine minus nearest negative cosine; AG and GA macro mean',
            'config':cfg,'variants':{}}
    variants=[('baseline',None,None)] + [(group+'_alpha'+str(alpha),group,float(alpha)) for group in cfg['GROUPS'] for alpha in cfg['ALPHAS']]
    before=None
    for name,group,alpha in variants:
        print('Evaluating '+name,flush=True)
        if group is None: state=b
        else:
            indices={int(i)-1 for i in cfg['GROUPS'][group]};state=mix_state(b,client['Aerial'],client['Ground'],indices,alpha)
            for k,v in b.items():
                parts=k.split('.');selected=len(parts)>2 and parts[0]=='blocks' and parts[1].isdigit() and int(parts[1]) in indices
                if not selected and not torch.equal(state[k],v):raise AssertionError('Unexpected modification '+k)
        model.backbone.load_state_dict(state);del state
        qv=extract(model,mc,q,cfg['BATCH_SIZE']);gv=extract(model,mc,g,cfg['BATCH_SIZE'])
        records={};protocol={}
        for a,z,label in [('Aerial','Aerial','AA'),('Ground','Ground','GG'),('Aerial','Ground','AG'),('Ground','Aerial','GA')]:
            records[label]=protocol_rows(q,qv,g,gv,a,z,model.device);protocol[label]=summarize_records(records[label])
        if before is None:before=records
        summary={}
        for key,pair in [('same',('AA','GG')),('cross',('AG','GA'))]:
            summary[key+'_map']=float(np.mean([protocol[x]['mAP']['mean'] for x in pair]));summary[key+'_rank1_margin']=float(np.mean([protocol[x]['rank1_margin']['mean'] for x in pair]))
        diff={}
        if group is not None:
            for key,pair in [('same',('AA','GG')),('cross',('AG','GA'))]:
                diff[key]={m:bootstrap(before,records,pair,m,cfg['BOOTSTRAP_DRAWS'],cfg['BOOTSTRAP_SEED']) for m in ('mAP','rank1_margin')}
            for p in ('AA','GG','AG','GA'):
                diff[p]={m:bootstrap(before,records,(p,),m,cfg['BOOTSTRAP_DRAWS'],cfg['BOOTSTRAP_SEED']) for m in ('mAP','rank1_margin')}
        result['variants'][name]={'group':group,'aerial_alpha':alpha,'protocols':protocol,'summary':summary,'paired_bootstrap_vs_baseline':diff}
        target=out/'results.json';tmp=out/'results.tmp';tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(target)
        print('{} same_mAP={:.4f} cross_mAP={:.4f} cross_margin={:.5f}'.format(name,summary['same_map'],summary['cross_map'],summary['cross_rank1_margin']),flush=True)
    print('All nine evaluations complete',flush=True)

if __name__=='__main__':main()
