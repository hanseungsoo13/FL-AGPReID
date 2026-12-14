#!/usr/bin/env python3
"""Analyze parameter/feature drift, query margins, and rank-1 transitions."""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from scipy.stats import pearsonr, spearmanr
from fastreid.federated.analysis import parameter_drift, query_metrics, transitions, gallery_metadata
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from eval_fl import extract

PROTOCOLS = [('AA','Aerial','Aerial'),('GG','Ground','Ground'),('AG','Aerial','Ground'),('GA','Ground','Aerial')]


def csvout(path, rows):
    with open(path,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0].keys())); writer.writeheader(); writer.writerows(rows)


def backbone(state):
    return {k[9:]:v for k,v in state.items() if k.startswith('backbone.')}


def savefig(path):
    plt.tight_layout(); plt.savefig(str(path),dpi=180); plt.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config-file',required=True)
    args=parser.parse_args()
    with open(args.config_file) as f: run=yaml.safe_load(f)
    global METHODS
    METHODS=run['METHODS']
    out=Path(run['OUTPUT']); batch_size=run['BATCH_SIZE']
    if out.exists():
        saved_config=out/'run_config.yml'
        if not saved_config.is_file() or yaml.safe_load(saved_config.read_text()) != run:
            raise ValueError('Existing output config differs or is missing: {}'.format(out))
    for root in METHODS.values():
        for name in ('checkpoint.pth','test.json'):
            if not Path(root,name).is_file(): raise FileNotFoundError(str(Path(root,name)))
    out.mkdir(parents=True,exist_ok=True); cache=out/'features'; cache.mkdir(exist_ok=True)
    with open(out/'run_config.yml','w') as f: yaml.safe_dump(run,f,sort_keys=False)
    base=torch.load(METHODS['FedAvg']+'/checkpoint.pth',map_location='cpu')
    settings=dict(base['settings']); settings['DEVICE']=run['DEVICE']; _,query,gallery=load_data(settings)
    data={(view,kind):[item for item in records if item[3]==view] for kind,records in [('q',query),('g',gallery)] for view in ('Aerial','Ground')}
    reference=base['global_backbone']; layer_rows=[]; feature_rows=[]; margin_rows=[]; query_rows=[]; distribution=[]; all_query={}; old=[]
    for method,root in METHODS.items():
        print('START',method,flush=True)
        checkpoint=base if method=='FedAvg' else torch.load(root+'/checkpoint.pth',map_location='cpu')
        if checkpoint['train_ids']!=base['train_ids'] or checkpoint['val_ids']!=base['val_ids']: raise ValueError('Different train/validation IDs: '+method)
        g=checkpoint['global_backbone']
        if not all(torch.equal(reference[k],g[k]) for k in reference):
            print('WARNING global backbone differs from FedAvg reference:',method,flush=True)
        states=checkpoint['clients']
        if method!='FedAvg':
            a=backbone(states['Aerial']); b=backbone(states['Ground'])
            for kind,ds in [('Aerial',parameter_drift(reference,a)),('Ground',parameter_drift(reference,b)),('A-G',parameter_drift(reference,a,b))]:
                for layer,value in sorted(ds.items(),key=lambda x:int(x[0].split('.')[1])):
                    layer_rows.append(dict(method=method,comparison=kind,layer=int(layer.split('.')[1])+1,relative_l2=value))
        feats={}
        for view in ('Aerial','Ground'):
            paths={kind:cache/(method.replace(' ','_')+'_'+view+'_'+kind+'.npy') for kind in ('q','g')}
            if not all(path.is_file() for path in paths.values()):
                cfg=make_cfg(settings,states[view]['heads.weight'].shape[0],False)
                model=build_model(cfg); model.load_state_dict(states[view])
                if method=='FedAvg': model.backbone.load_state_dict(reference)
                model.eval()
                for kind,path in paths.items():
                    if not path.is_file():
                        values=extract(model,cfg,data[(view,kind)],batch_size).numpy()
                        np.save(str(path),values)
                del model
            for kind,path in paths.items():
                feats[(view,kind)]=np.load(str(path))
                if len(feats[(view,kind)])!=len(data[(view,kind)]): raise ValueError('Invalid feature cache: {}'.format(path))
        if method=='FedAvg': base_features={k:v.copy() for k,v in feats.items()}
        else:
            drifts={}
            for view in ('Aerial','Ground'):
                f=np.concatenate([feats[(view,k)] for k in ('q','g')]); gfeat=np.concatenate([base_features[(view,k)] for k in ('q','g')])
                drifts[view]=float(np.mean(1-np.sum(f*gfeat,axis=1)))
            with open(root+'/test.json') as f: original=json.load(f)['protocols']
            feature_rows.append(dict(method=method,aerial=drifts['Aerial'],ground=drifts['Ground'],mean=(drifts['Aerial']+drifts['Ground'])/2,cross_map=(original['AG']['mAP']+original['GA']['mAP'])/2))
        protocol_results={}
        for label,qview,gview in PROTOCOLS:
            qitems,gitems=data[(qview,'q')],data[(gview,'g')]
            # Match eval_fl's CPU torch.mv and float32 ranking, including tie behavior.
            q=torch.from_numpy(feats[(qview,'q')]); g=torch.from_numpy(feats[(gview,'g')])
            metadata=gallery_metadata(gitems); ids,cams,names=metadata
            rows=[]; sample_rng=np.random.RandomState(42)
            for idx,(item,vector) in enumerate(zip(qitems,q)):
                distances=(1-torch.mv(g,vector)).numpy(); sims=1-distances
                metrics=query_metrics(item,gitems,sims,metadata,distance=distances)
                if metrics is None: continue
                key=os.path.basename(item[0]); rows.append((key,metrics))
                query_rows.append(dict(method=method,protocol=label,query=key,**metrics))
                # Deterministic query-balanced negative samples; every positive retained.
                keep=(names!=key)&~((ids==item[1])&(cams==item[2])); pos=np.flatnonzero(keep&(ids==item[1])); neg=np.flatnonzero(keep&(ids!=item[1]))
                chosen=sample_rng.choice(neg,size=min(128,len(neg)),replace=False)
                for typ,indices in [('positive',pos),('negative',chosen)]:
                    distribution.extend(dict(method=method,protocol=label,query=key,pair=typ,similarity=float(sims[i])) for i in indices)
            protocol_results[label]={key:m for key,m in rows}
            valid=len(rows)
            mr=dict(method=method,protocol=label,valid_queries=valid,invalid_queries=len(qitems)-valid,ties=sum(m['tie'] for _,m in rows))
            for key in ('positive_mean','negative_mean','margin','hard_margin','r1_margin','ap','rank1'):
                mr[key]=float(np.mean([m[key] for _,m in rows])) if rows else None
            margin_rows.append(mr)
            with open(root+'/test.json') as f: saved=json.load(f)['protocols'][label]
            if valid!=saved['valid_queries'] or abs(mr['ap']-saved['mAP'])>1e-5 or abs(mr['rank1']-saved['rank1'])>1e-5:
                raise ValueError('Reproduced metrics disagree with saved result: {} {}'.format(method,label))
        all_query[method]=protocol_results
        del checkpoint,feats
        print('DONE',method,flush=True)
    transition_rows=[]
    for method in METHODS:
        if method=='FedAvg': continue
        for label,_,_ in PROTOCOLS:
            baseq=all_query['FedAvg'][label]; current=all_query[method][label]
            if set(baseq)!=set(current): raise ValueError('Valid query sets differ')
            keys=sorted(baseq); t=transitions([baseq[k]['rank1'] for k in keys],[current[k]['rank1'] for k in keys])
            transition_rows.append(dict(method=method,protocol=label,total=len(keys),**t,net_gain=t['improved']-t['degraded'],improved_pct=100*t['improved']/len(keys),degraded_pct=100*t['degraded']/len(keys)))
    for name,rows in [('parameter_drift.csv',layer_rows),('feature_drift.csv',feature_rows),('similarity_margin.csv',margin_rows),('retrieval_transition.csv',transition_rows),('query_metrics.csv',query_rows),('similarity_samples.csv',distribution)]: csvout(out/name,rows)
    correlation={}
    for group,rows in [('all',feature_rows),('FT',[r for r in feature_rows if 'Ditto FT' in r['method']]),('Joint',[r for r in feature_rows if 'Joint' in r['method']])]:
        if len(rows)>=3:
            x=[r['mean'] for r in rows]; y=[r['cross_map'] for r in rows]
            correlation[group]=dict(n=len(rows),pearson=float(pearsonr(x,y)[0]),spearman=float(spearmanr(x,y)[0]))
        else: correlation[group]=dict(n=len(rows),note='too few observations for meaningful correlation')
    with open(out/'correlation.json','w') as f: json.dump(correlation,f,indent=2)
    for comparison in ('Aerial','Ground','A-G'):
        plt.figure(figsize=(9,5))
        for method in METHODS:
            rows=[r for r in layer_rows if r['comparison']==comparison and r['method']==method]
            if rows: plt.plot([r['layer'] for r in rows],[r['relative_l2'] for r in rows],marker='o',markersize=3,label=method)
        plt.xlabel('Transformer block'); plt.ylabel('Relative L2 drift'); plt.title(comparison+' parameter drift'); plt.xticks(range(1,13)); plt.legend(fontsize=7); plt.grid(alpha=.2); savefig(out/('layer_drift_'+comparison.replace('-','_').lower()+'.png'))
    plt.figure(figsize=(10,5)); x=np.arange(len(feature_rows)); width=.36
    for offset,key in [(-width/2,'aerial'),(width/2,'ground')]: plt.bar(x+offset,[r[key] for r in feature_rows],width,label=key)
    plt.xticks(x,[r['method'] for r in feature_rows],rotation=25,ha='right'); plt.ylabel('Mean 1 - cosine'); plt.legend(); savefig(out/'feature_drift.png')
    selected=['FedAvg','FedAvg + FT','Ditto FT 2']; fig,axs=plt.subplots(1,3,figsize=(15,4),sharey=True)
    for ax,method in zip(axs,selected):
        for typ in ('positive','negative'):
            vals=[r['similarity'] for r in distribution if r['method']==method and r['protocol'] in ('AG','GA') and r['pair']==typ]
            ax.hist(vals,bins=50,range=(-1,1),density=True,alpha=.55,label=typ)
        ax.set_title(method); ax.set_xlabel('cosine similarity'); ax.legend()
    axs[0].set_ylabel('density'); savefig(out/'similarity_distribution.png')
    plt.figure(figsize=(11,5)); labels=[]; gains=[]
    for r in transition_rows:
        labels.append(r['method']+' '+r['protocol']); gains.append(r['net_gain'])
    plt.bar(np.arange(len(gains)),gains); plt.axhline(0,color='black',linewidth=.8); plt.xticks(np.arange(len(gains)),labels,rotation=75,ha='right',fontsize=7); plt.ylabel('Improved - degraded queries'); savefig(out/'retrieval_transition.png')
    manifest={'methods':METHODS,'device':settings['DEVICE'],'split':'official query/gallery','feature':'pre-BN, L2 normalized global token minus view token','same_camera_rule':'exclude same ID and same camera','duplicate_rule':'exclude identical basename','ties':'exact best-positive == best-negative; rank1 matches existing numpy argsort', 'ranking':'CPU float32 torch.mv, same as eval_fl','negative_sampling':'up to 128 uniformly sampled per query only for plots; metrics use all negatives','feature_drift_population':'all query and gallery images, including any cross-split duplicate','seed':42,'layer_cls_analysis':'not implemented; final retrieval features used','correlation':correlation}
    with open(out/'manifest.json','w') as f: json.dump(manifest,f,indent=2)
    print('ANALYSIS COMPLETE',out,flush=True)

if __name__=='__main__': main()
