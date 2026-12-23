#!/usr/bin/env python3
"""Analyze per-block global/local patch drift and cross-view identity margin."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from fastreid.data.common import CommDataset
from fastreid.data.build import fast_batch_collator
from fastreid.data.transforms import build_transforms
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.cargo_feature_space_analysis import protocol_rows,summarize_records
from tools.cargo_layer_parameter_mixing import bootstrap


def feature_drifts(global_tokens,local_tokens):
    if global_tokens.shape!=local_tokens.shape or global_tokens.ndim!=3 or global_tokens.shape[1]<2:raise ValueError('Expected matching CLS and patch tokens')
    dist=1-F.cosine_similarity(global_tokens.float(),local_tokens.float(),dim=-1,eps=1e-8)
    return dist[:,0],dist[:,1:].mean(dim=1)


def save_json(path,result):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(path)


def build_features(name,model,reference,items,cfg,batch,out):
    layers=len(model.backbone.blocks);dim=cfg.MODEL.BACKBONE.FEAT_DIM
    path=out/(name+'.features.tmp');features=np.memmap(str(path),dtype='float32',mode='w+',shape=(layers,len(items),dim))
    cls_drift=np.empty((layers,len(items)),dtype='float32') if reference is not None else None
    patch_drift=np.empty((layers,len(items)),dtype='float32') if reference is not None else None
    local_outputs=[];global_outputs=[]
    handles=[b.register_forward_hook(lambda m,i,o:local_outputs.append(o.detach())) for b in model.backbone.blocks]
    if reference is not None:handles += [b.register_forward_hook(lambda m,i,o:global_outputs.append(o.detach())) for b in reference.backbone.blocks]
    ds=CommDataset(items,build_transforms(cfg,is_train=False),relabel=False)
    loader=DataLoader(ds,batch_size=batch,num_workers=cfg.DATALOADER.NUM_WORKERS,collate_fn=fast_batch_collator)
    offset=0
    with torch.no_grad():
        for entry in loader:
            x=entry['images'].to(model.device);x=(x-model.pixel_mean)/model.pixel_std
            local_outputs[:]=[];global_outputs[:]=[]
            final=model.backbone(x).flatten(1)
            if reference is not None:reference.backbone(x)
            if len(local_outputs)!=layers or (reference is not None and len(global_outputs)!=layers):raise ValueError('Unexpected number of block outputs')
            sl=slice(offset,offset+len(x))
            for li in range(layers):
                z=final if li==layers-1 else local_outputs[li][:,0]
                features[li,sl]=F.normalize(z.float(),dim=1).cpu().numpy()
                if reference is not None:
                    c,p=feature_drifts(global_outputs[li],local_outputs[li]);cls_drift[li,sl]=c.cpu().numpy();patch_drift[li,sl]=p.cpu().numpy()
            offset+=len(x)
            if offset%(batch*100)<len(x):print('{} extracted {}/{}'.format(name,offset,len(items)),flush=True)
    for h in handles:h.remove()
    features.flush()
    if reference is not None:np.savez_compressed(str(out/(name+'_image_drift.npz')),cls_drift=cls_drift,patch_drift=patch_drift)
    return features,path,cls_drift,patch_drift


def identity_balanced_drift_compare(before,after,ids,views,selection,draws,seed):
    mask=np.ones(len(ids),dtype=bool) if selection=='All' else views==selection
    groups,inverse=np.unique(ids[mask],return_inverse=True)
    delta=(after[mask]-before[mask]).astype(np.float64)
    diff=np.bincount(inverse,weights=delta)/np.bincount(inverse)
    rng=np.random.RandomState(seed)
    samples=diff[rng.randint(len(diff),size=(draws,len(diff)))].mean(1)
    return {'identity_count':len(groups),'mean_delta_identity_weighted':float(diff.mean()),'ci95':[float(np.percentile(samples,2.5)),float(np.percentile(samples,97.5))]}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config-file',required=True);args=ap.parse_args();cfg=yaml.safe_load(Path(args.config_file).read_text());out=Path(cfg['OUTPUT']);out.mkdir(parents=True,exist_ok=False);(out/'config.yml').write_text(Path(args.config_file).read_text())
    train,q,g=load_data({'DATASET':cfg['DATASET'],'DATA_ROOT':cfg['DATA_ROOT']});unique={x[0]:x for x in q+g};items=list(unique.values());idx={x[0]:i for i,x in enumerate(items)};qi=np.array([idx[x[0]] for x in q]);gi=np.array([idx[x[0]] for x in g]);ids=np.array([x[1] for x in items]);views=np.array([x[3] for x in items])
    if {x[1] for x in train}&set(ids):raise ValueError('Train/test ID overlap')
    result={'config':cfg,'drift_definition':'same input eval-mode local vs after-aggregation global of SAME round; per-image mean cosine distance over matching patch tokens; CLS separately',
            'caveat':'round-start global teacher from previous round is not used here. Round 60 learning rate is very small. Single seed; test-set exploratory; block-12 retrieval uses final norm but block-12 token drift is pre-norm',
            'margin_definition':'nearest cross-view positive similarity minus hardest negative similarity, AG/GA equal-weight macro',
            'image_count':len(items),'query_count':len(q),'gallery_count':len(g),'cases':{},'comparisons':{}}
    cached_records={};drift_cache={}
    for round_no in cfg['ROUNDS']:
        for method,directory in cfg['METHODS'].items():
            case='{}_round{}'.format(method,round_no);path=Path(directory)/('round_%02d.pth'%round_no)
            print('CASE {} loading {}'.format(case,path),flush=True);ck=torch.load(str(path),map_location='cpu')
            if ck['round']!=round_no or set(ck['clients'])!={'Aerial','Ground'}:raise ValueError('Unexpected checkpoint')
            settings=dict(ck['settings']);settings['DEVICE']=cfg['DEVICE'];settings['WORKERS']=cfg['WORKERS'];modelcfg=make_cfg(settings,ck['clients']['Aerial']['heads.weight'].shape[0],False)
            reference=build_model(modelcfg);reference.backbone.load_state_dict(ck['global_backbone']);reference.eval()
            result['cases'][case]={'checkpoint':str(path),'models':{}}
            for name in ('global','Aerial_local','Ground_local'):
                if name=='global': model=reference;ref=None
                else:
                    view=name.split('_')[0];state={k[len('backbone.'):]:v for k,v in ck['clients'][view].items() if k.startswith('backbone.')}
                    model=build_model(modelcfg);model.backbone.load_state_dict(state);model.eval();ref=reference
                tag=case+'_'+name
                f,temp,cls,patch=build_features(tag,model,ref,items,modelcfg,cfg['BATCH_SIZE'],out)
                entry={'layers':{}};cached_records[(round_no,method,name)]={}
                for li in range(12):
                    records={};metrics={}
                    for a,b,label in [('Aerial','Ground','AG'),('Ground','Aerial','GA')]:
                        records[label]=protocol_rows(q,f[li,qi],g,f[li,gi],a,b,model.device);metrics[label]=summarize_records(records[label])
                    cached_records[(round_no,method,name)][li]=records
                    summary={'cross_rank1_margin':float(np.mean([metrics[k]['rank1_margin']['mean'] for k in ('AG','GA')])),
                             'cross_hard_margin':float(np.mean([metrics[k]['hard_margin']['mean'] for k in ('AG','GA')])),
                             'cross_positive_mean_margin':float(np.mean([metrics[k]['mean_margin']['mean'] for k in ('AG','GA')])),
                             'cross_map':float(np.mean([metrics[k]['mAP']['mean'] for k in ('AG','GA')]))}
                    if patch is not None:
                        summary['drift']={group:{'patch_mean':float(patch[li,views==group].mean()),'cls_mean':float(cls[li,views==group].mean()),'n_images':int((views==group).sum())} for group in ('Aerial','Ground')}
                        summary['drift']['All']={'patch_mean':float(patch[li].mean()),'cls_mean':float(cls[li].mean()),'n_images':len(items)}
                    entry['layers'][str(li+1)]={'summary':summary,'protocols':metrics}
                    print('{} L{} cross_margin={:.5f} cross_map={:.4f}'.format(tag,li+1,summary['cross_rank1_margin'],summary['cross_map']),flush=True)
                if patch is not None:drift_cache[(round_no,method,name)]=(cls,patch)
                result['cases'][case]['models'][name]=entry;save_json(out/'results.json',result)
                del f;temp.unlink()
                if ref is not None:del model
            del reference,ck
        if {'prototype','early_prototype'} <= set(cfg['METHODS']):
            comp={}
            for name in ('global','Aerial_local','Ground_local'):
                layers={}
                for li in range(12):
                    x=cached_records[(round_no,'prototype',name)][li];y=cached_records[(round_no,'early_prototype',name)][li]
                    vals={'margin':bootstrap(x,y,('AG','GA'),'rank1_margin',cfg['BOOTSTRAP_DRAWS'],cfg['SEED']),
                          'map':bootstrap(x,y,('AG','GA'),'mAP',cfg['BOOTSTRAP_DRAWS'],cfg['SEED'])}
                    if name!='global':
                        d0=drift_cache[(round_no,'prototype',name)];d1=drift_cache[(round_no,'early_prototype',name)]
                        vals['drift']={kind:{group:identity_balanced_drift_compare(d0[j][li],d1[j][li],ids,views,group,cfg['BOOTSTRAP_DRAWS'],cfg['SEED']) for group in ('Aerial','Ground','All')} for j,kind in enumerate(('cls','patch'))}
                    layers[str(li+1)]=vals
                comp[name]=layers
            result['comparisons']['round_'+str(round_no)]={'description':'early_prototype minus prototype; query-stratified bootstrap for AG/GA; drift paired identity-balanced bootstrap','models':comp};save_json(out/'results.json',result)
            for method in cfg['METHODS']:
                for name in ('Aerial_local','Ground_local'):drift_cache.pop((round_no,method,name),None)
    print('All requested analysis complete',flush=True)

if __name__=='__main__':main()
