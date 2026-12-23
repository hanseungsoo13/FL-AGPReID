#!/usr/bin/env python3
"""CARGO same-image block representation, retrieval and ID-disjoint view probe."""
import argparse
import json
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from fastreid.data.common import CommDataset
from fastreid.data.build import fast_batch_collator
from fastreid.data.transforms import build_transforms
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.cargo_feature_space_analysis import protocol_rows, summarize_records


def atomic_json(path, obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config-file',required=True);args=ap.parse_args()
    settings=yaml.safe_load(Path(args.config_file).read_text())
    out=Path(settings['OUTPUT']);out.mkdir(parents=True,exist_ok=False)
    (out/'config.yml').write_text(Path(args.config_file).read_text())
    data_settings={'DATASET':settings['DATASET'],'DATA_ROOT':settings['DATA_ROOT']}
    train,query,gallery=load_data(data_settings)
    if {x[1] for x in train}&{x[1] for x in query+gallery}: raise ValueError('CARGO train/test identity overlap')
    unique={x[0]:x for x in query+gallery};items=list(unique.values());index={x[0]:i for i,x in enumerate(items)}
    qi=np.array([index[x[0]] for x in query]);gi=np.array([index[x[0]] for x in gallery])
    ids=sorted(set(x[1] for x in items));random.Random(settings['PROBE_SEED']).shuffle(ids)
    cut=int(len(ids)*settings['PROBE_TRAIN_FRACTION']);trainids=set(ids[:cut]);testids=set(ids[cut:])
    tr=np.array([i for i,x in enumerate(items) if x[1] in trainids]);te=np.array([i for i,x in enumerate(items) if x[1] in testids])
    y=np.array([int(x[3]=='Aerial') for x in items]);assert not trainids&testids and len(set(y[tr]))==len(set(y[te]))==2
    result={'protocol':'official CARGO query/gallery, exclude duplicate file and same-camera positive; all representations L2 normalized',
            'layer_feature':'blocks 1-11 raw CLS after each block; block 12 final LayerNorm CLS (same as official backbone); untrained intermediate features',
            'probe':'StandardScaler + balanced logistic regression on non-overlapping test-split IDs; 70/30 ID split',
            'positive_similarity':'per-query mean positive cosine, macro mean of AG and GA',
            'margin':'per-query nearest positive cosine minus highest negative cosine, macro mean of AG and GA',
            'caveat':'single seed; FedAvg local and global are round 20; central is epoch 20, camera-budget setting MATCH_CAMERA_UPDATES=true; same backbone but update budgets/training differ',
            'n_images':len(items),'probe_train_ids':len(trainids),'probe_test_ids':len(testids),'settings':settings,'models':{}}
    models=[('Centralized',settings['CENTRAL_CHECKPOINT'],'global'),('FedAvg',settings['FEDAVG_CHECKPOINT'],'global'),('Aerial_local',settings['FEDAVG_CHECKPOINT'],'Aerial'),('Ground_local',settings['FEDAVG_CHECKPOINT'],'Ground')]
    for name,path,kind in models:
        print('model={} loading {}'.format(name,path),flush=True)
        ck=torch.load(path,map_location='cpu');s=dict(ck['settings']);s['DEVICE']=settings['DEVICE'];s['WORKERS']=settings['WORKERS']
        if ck['round']!=20: raise ValueError('Expected round/epoch 20')
        if s['VDT_CONFIG']!='configs/CARGO/ViT_camera.yml':raise ValueError('Unexpected backbone configuration')
        state=ck['clients'][kind if kind!='global' else 'Aerial'];cfg=make_cfg(s,state['heads.weight'].shape[0],False)
        model=build_model(cfg);model.load_state_dict(state)
        if kind=='global':model.backbone.load_state_dict(ck['global_backbone'])
        model.eval();dim=cfg.MODEL.BACKBONE.FEAT_DIM;L=len(model.backbone.blocks)
        if L!=12:raise ValueError('Expected 12 ViT blocks')
        cache=out/(name+'.features.tmp');arr=np.memmap(str(cache),dtype='float32',mode='w+',shape=(L,len(items),dim))
        captured=[];hooks=[blk.register_forward_hook(lambda m,i,o: captured.append(o[:,0].detach().clone())) for blk in model.backbone.blocks]
        ds=CommDataset(items,build_transforms(cfg,is_train=False),relabel=False)
        loader=DataLoader(ds,batch_size=settings['BATCH_SIZE'],num_workers=settings['WORKERS'],collate_fn=fast_batch_collator)
        offset=0
        with torch.no_grad():
            for batch in loader:
                image=batch['images'].to(model.device);image=(image-model.pixel_mean)/model.pixel_std;captured[:]=[]
                final=model.backbone(image).flatten(1)
                if len(captured)!=L:raise ValueError('Invalid block capture')
                for layer,z in enumerate(captured):
                    z=final if layer==L-1 else z
                    arr[layer,offset:offset+len(image)]=F.normalize(z.float(),dim=1).cpu().numpy()
                offset+=len(image)
                if offset%(settings['BATCH_SIZE']*100)<len(image):print('{} extract {}/{}'.format(name,offset,len(items)),flush=True)
        for h in hooks:h.remove()
        arr.flush();del loader,ds,model,ck,state
        result['models'][name]={'checkpoint':path,'checkpoint_round':20,'layers':{}}
        for li in range(L):
            print('{} layer {}/{} metrics'.format(name,li+1,L),flush=True)
            f=arr[li];protocols={}
            for qv,gv,label in [('Aerial','Aerial','AA'),('Ground','Ground','GG'),('Aerial','Ground','AG'),('Ground','Aerial','GA')]:
                protocols[label]=summarize_records(protocol_rows(query,f[qi],gallery,f[gi],qv,gv,settings['DEVICE']))
            clf=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',solver='liblinear',random_state=settings['PROBE_SEED'],max_iter=settings['PROBE_MAX_ITER']))
            clf.fit(np.asarray(f[tr]),y[tr]);p=clf.predict_proba(np.asarray(f[te]))[:,1]
            macro=lambda keys,metric:float(np.mean([protocols[k][metric]['mean'] for k in keys]))
            summary={'same_map':macro(('AA','GG'),'mAP'),'cross_map':macro(('AG','GA'),'mAP'),
                     'cross_positive_similarity':1-macro(('AG','GA'),'mean_pos'),
                     'cross_rank1_margin':macro(('AG','GA'),'rank1_margin'),
                     'cross_hard_negative_similarity':1-macro(('AG','GA'),'hard_neg'),
                     'view_auc':float(roc_auc_score(y[te],p)),
                     'view_balanced_accuracy':float(balanced_accuracy_score(y[te],p>=.5))}
            result['models'][name]['layers'][str(li+1)]={'summary':summary,'protocols':protocols}
            atomic_json(out/'results.json',result)
            print('{} layer={} same={:.4f} cross={:.4f} auc={:.4f}'.format(name,li+1,summary['same_map'],summary['cross_map'],summary['view_auc']),flush=True)
        del arr;cache.unlink();print('{} complete'.format(name),flush=True)
    print('All four models complete',flush=True)

if __name__=='__main__':main()
