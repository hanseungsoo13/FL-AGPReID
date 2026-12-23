#!/usr/bin/env python3
"""Evaluate two one-round branches on identical CARGO query/gallery images."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
import yaml
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.cargo_start_global_split_drift import extract
from tools.cargo_feature_space_analysis import protocol_rows,summarize_records
from tools.cargo_layer_parameter_mixing import bootstrap
from tools.eval_camera_fl_fast import compute


def same_states(a,b):
    return set(a)==set(b) and all(torch.equal(a[k],b[k]) for k in a)


def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);cfg=yaml.safe_load(Path(p.parse_args().config).read_text())
    a=torch.load(cfg['CHECKPOINTS']['prototype'],map_location='cpu');b=torch.load(cfg['CHECKPOINTS']['early'],map_location='cpu');start=cfg['START_ROUND']
    if a['round']!=start+1 or b['round']!=start+1:raise ValueError('Wrong checkpoint round')
    sa=a['settings'];sb=b['settings']
    for k in ('DATASET','DATA_ROOT','VDT_CONFIG','PRETRAIN','SEED','METHOD','CLIENT_SPLIT','ROUNDS','LOCAL_EPOCHS','BATCH_SIZE','INSTANCES','WORKERS','LR','WARMUP_FRACTION','AMP','AGGREGATION_WEIGHTING','CAMERA_OBJECTIVE','OBJECTIVE_WEIGHT','OBJECTIVE_TEMPERATURE','RESUME_CHECKPOINT'):
        if sa.get(k)!=sb.get(k):raise ValueError('Branch settings differ: '+k)
    if sa['EARLY_WEIGHT']!=0 or sb['EARLY_WEIGHT']!=1 or sb['EARLY_BLOCK']!=6:raise ValueError('Wrong objective settings')
    if start==0:
        x=torch.load(str(Path(sa['OUTPUT'])/'start_round0.pth'),map_location='cpu');y=torch.load(str(Path(sb['OUTPUT'])/'start_round0.pth'),map_location='cpu')
        if not same_states(x['global_backbone'],y['global_backbone']) or any(not same_states(x['clients'][k],y['clients'][k]) for k in x['clients']):raise ValueError('Initial models differ')
        del x,y
    else:
        source=torch.load(sa['RESUME_CHECKPOINT'],map_location='cpu')
        if source['round']!=start:raise ValueError('Wrong common source checkpoint')
        del source
    out=Path(cfg['OUTPUT']);out.mkdir(parents=True,exist_ok=False);(out/'config.yml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    train,q,g=load_data({'DATASET':cfg['DATASET'],'DATA_ROOT':cfg['DATA_ROOT']})
    if {x[1] for x in train}&{x[1] for x in q+g}:raise ValueError('Train/test ID overlap')
    items=list({x[0]:x for x in q+g}.values());idx={x[0]:i for i,x in enumerate(items)};qi=np.array([idx[x[0]] for x in q]);gi=np.array([idx[x[0]] for x in g])
    result={'start_round':start,'description':'Paired branches from identical prototype global/clients; 60-round LR schedule. L1–11 CLS, L12 final-normalized CLS; cosine normalized.', 'caveat':'one training seed; round 20 and 40 resume without original RNG/sampler state; ID-disjoint CARGO test; exploratory', 'query_count':len(q),'gallery_count':len(g),'image_count':len(items),'models':{},'comparisons':{}}
    allrecords={}
    for name,ck in [('prototype',a),('early',b)]:
        s=dict(ck['settings']);s['DEVICE']=cfg['DEVICE'];s['WORKERS']=cfg['WORKERS'];mcfg=make_cfg(s,ck['clients']['Aerial']['heads.weight'].shape[0],False)
        model=build_model(mcfg);model.backbone.load_state_dict(ck['global_backbone']);model.eval()
        f,fp,_,_,_=extract(name,model,None,items,mcfg,cfg['BATCH_SIZE'],out)
        result['models'][name]={'checkpoint':cfg['CHECKPOINTS'][name],'layers':{}};allrecords[name]={}
        for li in range(12):
            rec={};metric={}
            for v1,v2,label in [('Aerial','Ground','AG'),('Ground','Aerial','GA')]:
                rec[label]=protocol_rows(q,f[li,qi],g,f[li,gi],v1,v2,model.device);metric[label]=summarize_records(rec[label])
            allrecords[name][li]=rec
            result['models'][name]['layers'][str(li+1)]={'cross_rank1_margin':float(np.mean([metric[k]['rank1_margin']['mean'] for k in ('AG','GA')])), 'cross_map':float(np.mean([metric[k]['mAP']['mean'] for k in ('AG','GA')])), 'protocols':metric}
            print('{} L{} margin={:.6f} cross_mAP={:.4f}'.format(name,li+1,result['models'][name]['layers'][str(li+1)]['cross_rank1_margin'],result['models'][name]['layers'][str(li+1)]['cross_map']),flush=True)
        result['models'][name]['retrieval']=compute(q,g,np.asarray(f[11,qi]),np.asarray(f[11,gi]),'cargo');save(out/'results.json',result)
        del f;fp.unlink();del model
    for li in range(12):
        result['comparisons'][str(li+1)]={key:bootstrap(allrecords['prototype'][li],allrecords['early'][li],('AG','GA'),metric,cfg['BOOTSTRAP_DRAWS'],cfg['SEED']) for key,metric in [('cross_margin','rank1_margin'),('cross_mAP','mAP')]}
    save(out/'results.json',result);print('Paired evaluation complete',flush=True)
if __name__=='__main__':main()
