#!/usr/bin/env python3
"""Evaluate inference-time early-block interpolation of partial FedAvg clients."""
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
import yaml
from fastreid.federated.aggregation import weighted_average
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.federated.partial_aggregation import is_local_block
from fastreid.modeling import build_model
from tools.cargo_view_routed_early import routed_extract
from tools.eval_camera_fl_fast import compute


def build_mixed_states(global_state,clients,sizes,local_blocks,lam):
    if not 0<=lam<=1:raise ValueError('lambda must be in [0,1]')
    if set(clients)!={'Aerial','Ground'} or any(set(v)!=set(global_state) for v in clients.values()):raise ValueError('Unexpected client backbone keys')
    early={name:{k:v for k,v in state.items() if is_local_block(k,local_blocks)} for name,state in clients.items()}
    if not early['Aerial']:raise ValueError('No local-block parameters found')
    mean=weighted_average([early['Aerial'],early['Ground']],[sizes['Aerial'],sizes['Ground']])
    states={}
    for name in ('Aerial','Ground'):
        state=dict(global_state)
        for key,avg in mean.items():
            local=early[name][key]
            if not local.is_floating_point():
                if not torch.equal(local,avg):raise ValueError('Incompatible local integer buffer')
                state[key]=local
            elif lam==0:state[key]=avg
            elif lam==1:state[key]=local
            else:state[key]=avg*(1-lam)+local.float()*lam
        states[name]=state
    return states


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);args=p.parse_args();cfg=yaml.safe_load(Path(args.config).read_text())
    out=Path(cfg['OUTPUT']);out.mkdir(parents=True,exist_ok=False);(out/'config.yml').write_text(Path(args.config).read_text())
    c=torch.load(cfg['CHECKPOINT'],map_location='cpu')
    if c['round']!=60 or c['settings']['LOCAL_BLOCKS']!=cfg['LOCAL_BLOCKS']:raise ValueError('Unexpected checkpoint')
    base=c['global_backbone'];clients={n:{k[len('backbone.'):]:v for k,v in c['clients'][n].items() if k.startswith('backbone.')} for n in ('Aerial','Ground')}
    local_blocks={i-1 for i in cfg['LOCAL_BLOCKS']}
    settings=dict(c['settings']);settings['DEVICE']=cfg['DEVICE'];settings['WORKERS']=cfg['WORKERS']
    _,q,g=load_data(settings);mc=make_cfg(settings,c['clients']['Aerial']['heads.weight'].shape[0],False);model=build_model(mc);model.eval()
    old=json.load(open(cfg['EXISTING_LOCAL_EVALUATION']))
    if old['round']!=60:raise ValueError('Existing E5 result is not round 60')
    w={k:c['sizes'][k]/sum(c['sizes'].values()) for k in ('Aerial','Ground')}
    result={'checkpoint':cfg['CHECKPOINT'],'round':60,'weights':w,'method':'early view-specific model = (1-lambda)*sample-weighted local average + lambda*local; shared tensors unchanged; known-view routing; no retraining',
            'existing_E5_source':cfg['EXISTING_LOCAL_EVALUATION'],'config':cfg,'variants':{'lambda_1.00':old}}
    target=out/'results.json'
    for lam in cfg['LAMBDAS']:
        states=build_mixed_states(base,clients,c['sizes'],local_blocks,float(lam));name='lambda_{:.2f}'.format(lam)
        print('Evaluating '+name,flush=True)
        qf=routed_extract(model,mc,q,states,cfg['BATCH_SIZE']);gf=routed_extract(model,mc,g,states,cfg['BATCH_SIZE'])
        metrics=compute(q,g,qf.numpy(),gf.numpy(),settings['DATASET']);metrics['models']='view routed partial FedAvg early lambda {}'.format(lam);metrics['round']=60
        result['variants'][name]=metrics
        tmp=out/'results.tmp';tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(target)
        print('{} overall={}'.format(name,metrics['overall']),flush=True)
    print('All interpolation evaluations complete',flush=True)

if __name__=='__main__':main()
