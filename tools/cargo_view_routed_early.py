#!/usr/bin/env python3
"""Evaluate view-routed early local blocks with a shared global late backbone."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import yaml
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.eval_camera_fl import extract
from tools.eval_camera_fl_fast import compute
from tools.cargo_feature_space_analysis import protocol_rows, summarize_records
from tools.cargo_layer_parameter_mixing import mix_state, bootstrap


def routed_extract(model,cfg,items,states,batch_size):
    if any(item[3] not in states for item in items):raise ValueError('Unknown view in input')
    output=None
    for view in ('Aerial','Ground'):
        idx=[i for i,item in enumerate(items) if item[3]==view]
        if not idx:continue
        model.backbone.load_state_dict(states[view])
        feats=extract(model,cfg,[items[i] for i in idx],batch_size)
        if output is None:output=torch.empty((len(items),feats.shape[1]),dtype=feats.dtype)
        output[idx]=feats
        print('extracted {} {} images'.format(len(idx),view),flush=True)
    if output is None:raise ValueError('Empty input')
    return output


def protocols(q,g,qv,gv,device):
    rows={};summary={}
    for x,y,name in [('Aerial','Aerial','AA'),('Ground','Ground','GG'),('Aerial','Ground','AG'),('Ground','Aerial','GA')]:
        rows[name]=protocol_rows(q,qv,g,gv,x,y,device);summary[name]=summarize_records(rows[name])
    return rows,summary


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config-file',required=True);args=ap.parse_args()
    cfg=yaml.safe_load(Path(args.config_file).read_text());out=Path(cfg['OUTPUT']);out.mkdir(parents=True,exist_ok=False);(out/'config.yml').write_text(Path(args.config_file).read_text())
    ck=torch.load(cfg['CHECKPOINT'],map_location='cpu');assert ck['round']==20
    base=ck['global_backbone'];clients={n:{k[len('backbone.'):]:v for k,v in ck['clients'][n].items() if k.startswith('backbone.')} for n in ('Aerial','Ground')}
    indices={int(n)-1 for n in cfg['LOCAL_BLOCKS']}
    states={v:mix_state(base,clients['Aerial'],clients['Ground'],indices,1. if v=='Aerial' else 0.) for v in clients}
    for view,state in states.items():
        for k,v in base.items():
            bits=k.split('.');selected=len(bits)>2 and bits[0]=='blocks' and bits[1].isdigit() and int(bits[1]) in indices
            expected=clients[view][k] if selected else v
            if not torch.equal(state[k],expected):raise ValueError('Wrong weight {} {}'.format(view,k))
    s=dict(ck['settings']);s['DEVICE']=cfg['DEVICE'];s['WORKERS']=cfg['WORKERS'];_,q,g=load_data(s)
    modelcfg=make_cfg(s,ck['clients']['Aerial']['heads.weight'].shape[0],False);model=build_model(modelcfg);model.eval()
    result={'checkpoint':cfg['CHECKPOINT'],'round':20,'method':'Aerial images use Aerial local blocks 1-6; Ground images use Ground local blocks 1-6; all other backbone parameters use FedAvg global; no training or alignment',
            'protocol':'official query/gallery; same file and same-camera positive excluded; each image is routed by known view', 'config':cfg,'variants':{}}
    before=None
    for name in ('fedavg_global','view_routed_early_local'):
        print('Evaluating '+name,flush=True)
        if name=='fedavg_global':
            model.backbone.load_state_dict(base);qf=extract(model,modelcfg,q,cfg['BATCH_SIZE']);gf=extract(model,modelcfg,g,cfg['BATCH_SIZE'])
        else:
            qf=routed_extract(model,modelcfg,q,states,cfg['BATCH_SIZE']);gf=routed_extract(model,modelcfg,g,states,cfg['BATCH_SIZE'])
        rows,detail=protocols(q,g,qf,gf,model.device)
        retrieval=compute(q,g,qf.numpy(),gf.numpy(),s['DATASET'])
        retrieval['models']=name
        item={'retrieval':retrieval,'distance_protocols':detail}
        if before is None:before=rows
        else:
            item['paired_bootstrap_vs_global']={}
            for k,ps in [('AA',('AA',)),('GG',('GG',)),('AG',('AG',)),('GA',('GA',)),('same',('AA','GG')),('cross',('AG','GA'))]:
                item['paired_bootstrap_vs_global'][k]={m:bootstrap(before,rows,ps,m,cfg['BOOTSTRAP_DRAWS'],cfg['BOOTSTRAP_SEED']) for m in ('mAP','rank1_margin')}
        result['variants'][name]=item
        tmp=out/'results.tmp';tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(out/'results.json')
        print(name,'overall',retrieval['overall'],flush=True)
    print('Both evaluations complete',flush=True)

if __name__=='__main__':main()
