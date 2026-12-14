#!/usr/bin/env python3
"""Quantitative cross-view metrics on all eligible official-test IDs."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import torch
import yaml
from fastreid.federated.data import load_data
from fastreid.federated.feature_space import full_test_samples, full_cross_view_metrics
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.eval_fl import extract


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config-file',required=True);args=p.parse_args()
    with open(args.config_file) as f:c=yaml.safe_load(f)
    methods=[('fedavg_global',c['FEDAVG_GLOBAL'],'global'),('fedavg_ft',c['FEDAVG_FT'],'local'),('dwa_global',c['DWA_GLOBAL'],'global'),('dwa_ft',c['DWA_FT'],'local')]
    out=Path(c['OUTPUT'])
    if out.exists():raise FileExistsError('Choose a new OUTPUT: {}'.format(out))
    for _,path,_ in methods:
        if not Path(path).is_file():raise FileNotFoundError(path)
    out.mkdir(parents=True)
    reference=None;results={}
    for name,path,mode in methods:
        print('Loading {}: {}'.format(name,path),flush=True)
        ckpt=torch.load(path,map_location='cpu');s=ckpt['settings'].copy()
        keys=('DATASET','DATA_ROOT','VDT_CONFIG','SEED','BATCH_SIZE','INSTANCES','ROUNDS','LOCAL_EPOCHS','LR','VAL_FRACTION','TOY_IDS')
        current=({k:s.get(k) for k in keys},set(ckpt['train_ids']),ckpt['sizes'])
        if reference is None:
            reference=current
            train,query,gallery=load_data(s)
            items,excluded=full_test_samples(query+gallery)
            labels=np.array([x[1] for x in items]);views=np.array([x[3] for x in items])
            if set(labels)&reference[1]:raise ValueError('Test and train IDs overlap')
            if len(set(labels))<2:raise ValueError('At least two test IDs with both views required')
            manifest={'split':'official query + gallery, unique filenames; only IDs with both views','config':c,
                      'counts':{'images':len(items),'ids':len(set(labels)),'aerial_images':int((views=='Aerial').sum()),'ground_images':int((views=='Ground').sum()),**excluded},
                      'samples':[{'path':a,'id':int(b) if isinstance(b,(int,np.integer)) else str(b),'camera':int(cam),'view':v} for a,b,cam,v in items],
                      'embedding':'L2-normalized pre-neck global minus view feature',
                      'local_routing':'Aerial data uses Aerial personalized model; Ground data uses Ground personalized model',
                      'metrics':'pair-weighted: all aerial-ground image pairs; identity-weighted: equal ID for positives and equal ordered ID pairs for negatives; centroids: mean Euclidean distance between per-view means of normalized embeddings'}
            with (out/'manifest.json').open('x') as f:json.dump(manifest,f,indent=2,ensure_ascii=False)
            print('Selected:',manifest['counts'],flush=True)
            del train,query,gallery
        elif current != reference:raise ValueError('{} has different settings, train IDs or client sizes'.format(name))
        if mode=='local':
            expected=c['FEDAVG_GLOBAL'] if name=='fedavg_ft' else c['DWA_GLOBAL']
            if 'personalization' not in ckpt or Path(ckpt['personalization']['SOURCE']).resolve()!=Path(expected).resolve():raise ValueError('{} FT source mismatch'.format(name))
        if mode=='global' and ckpt.get('global_backbone') is None:raise ValueError('Missing global backbone')
        s['DEVICE']=c['DEVICE'];vectors=[None]*len(items)
        for view in ('Aerial','Ground'):
            inds=[i for i,x in enumerate(items) if x[3]==view];state=ckpt['clients'][view]
            cfg=make_cfg(s,state['heads.weight'].shape[0],False);model=build_model(cfg);model.load_state_dict(state)
            if mode=='global':model.backbone.load_state_dict(ckpt['global_backbone'])
            model.eval(); print('{}: extracting {} images for {}'.format(name,len(inds),view),flush=True)
            feats=extract(model,cfg,[items[i] for i in inds],int(c['BATCH_SIZE'])).numpy()
            for i,x in zip(inds,feats):vectors[i]=x
            del model,feats
            if str(c['DEVICE']).startswith('cuda'):torch.cuda.empty_cache()
        x=np.stack(vectors);metrics=full_cross_view_metrics(x,labels,views);results[name]=metrics
        with (out/(name+'_metrics.json')).open('x') as f:json.dump(metrics,f,indent=2,allow_nan=False)
        np.savez_compressed(str(out/(name+'_features.npz')),features=x,labels=labels,views=views)
        print('{} metrics: {}'.format(name,json.dumps(metrics)),flush=True)
        del ckpt,vectors,x
    with (out/'metrics.json').open('x') as f:json.dump(results,f,indent=2,allow_nan=False)
    with (out/'metrics.csv').open('x',newline='') as f:
        fields=['method','weighting','positive_similarity','negative_similarity','cross_view_margin','same_id_centroid_distance','positive_count','negative_count']
        w=csv.DictWriter(f,fields);w.writeheader()
        for name,summary in results.items():
            for weighting,d in summary.items():
                w.writerow({'method':name,'weighting':weighting,'positive_similarity':d['positive_similarity'],'negative_similarity':d['negative_similarity'],'cross_view_margin':d['cross_view_margin'],'same_id_centroid_distance':d['same_id_centroid_distance'],'positive_count':d.get('positive_pairs',d.get('positive_ids')),'negative_count':d.get('negative_pairs',d.get('negative_id_pairs'))})
    print('COMPLETE:',out,flush=True)

if __name__=='__main__':main()
