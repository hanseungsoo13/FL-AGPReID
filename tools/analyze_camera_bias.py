#!/usr/bin/env python3
"""Query-gallery similarity, camera bias, margins and retrieval by checkpoint."""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import yaml
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.eval_camera_fl import extract


def metadata(gallery):
    return {'pid': np.asarray([x[1] for x in gallery]), 'cam': np.asarray([x[2] for x in gallery]),
            'view': np.asarray([x[3] for x in gallery]), 'name': np.asarray([os.path.basename(x[0]) for x in gallery])}


def retrieval(scores, positive, keep):
    idx = np.flatnonzero(keep)
    if not len(idx): return None
    order = idx[np.argsort(1.0 - scores[idx])]
    pos = np.flatnonzero(positive[order])
    if not len(pos): return None
    return {'rank1': float(pos[0] == 0), 'rank5': float(pos[0] < 5), 'rank10': float(pos[0] < 10),
            'mAP': float(np.mean(np.arange(1, len(pos)+1)/(pos+1))), 'mINP': float(len(pos)/(pos[-1]+1))}


def summarize_query(query, gallery, similarities, meta=None):
    meta = meta if meta is not None else metadata(gallery)
    path, pid, cam, view = query
    same_id = meta['pid'] == pid; same_cam = meta['cam'] == cam
    valid = meta['name'] != os.path.basename(path)
    positive = same_id & ~same_cam & valid
    negatives = ~same_id & valid
    same_neg = negatives & same_cam; cross_neg = negatives & ~same_cam
    positive_score = float(np.max(similarities[positive])) if np.any(positive) else None
    def margin(mask):
        return float(positive_score - np.max(similarities[mask])) if positive_score is not None and np.any(mask) else None
    ranked = np.flatnonzero(negatives)
    ranked = ranked[np.argsort(1.0 - similarities[ranked])[:10]]
    def camera_counts(indices):
        return {str(int(c)): int(n) for c,n in zip(*np.unique(meta['cam'][indices], return_counts=True))}
    pair_counts = {}
    for label, mask in [('same_camera', same_cam), ('cross_camera_same_view', ~same_cam & (meta['view'] == view)), ('cross_camera_cross_view', ~same_cam & (meta['view'] != view))]:
        for suffix, ids in [('positive', same_id), ('negative', ~same_id)]: pair_counts[label+'_'+suffix] = int(np.sum(mask & ids & valid))
    standard = valid & ~(same_id & same_cam)
    return {'positive_cross_camera': positive_score, 'same_camera_negative_margin': margin(same_neg),
            'cross_camera_negative_margin': margin(cross_neg), 'pair_counts': pair_counts,
            'negative_pool_by_camera': camera_counts(np.flatnonzero(negatives)),
            'top10_negative_by_camera': camera_counts(ranked),
            'all': retrieval(similarities, positive, standard) if positive_score is not None else None,
            'remove_same_camera': retrieval(similarities, positive, valid & ~same_cam) if positive_score is not None else None}


def summarize_numbers(values):
    if not values: return {'count': 0, 'mean': None, 'median': None, 'nonpositive_fraction': None}
    x=np.asarray(values); return {'count': len(x), 'mean': float(x.mean()), 'median': float(np.median(x)), 'nonpositive_fraction': float(np.mean(x <= 0))}


def analyze(query, gallery, qvec, gvec, bins=200, batch_size=32):
    meta=metadata(gallery); qcams=sorted({x[2] for x in query}); gcams=sorted(set(meta['cam'].tolist()))
    hist={}; edges=np.linspace(-1,1,bins+1); edges[0] = -1.000001; edges[-1] = 1.000001
    for qc in qcams:
        for gc in gcams:
            for label in ('positive','negative'):
                hist['Cam{}-Cam{}-{}'.format(qc,gc,label)]={'count':0,'sum':0.,'histogram':np.zeros(bins,dtype=np.int64)}
    margins={'same_camera':[], 'cross_camera':[]}; top=Counter(); pool=Counter(); n_top_queries=0
    protocols={'ALL': [], 'ALL_no_same_camera': []}
    for a,b,k in [('Aerial','Aerial','AA'),('Ground','Ground','GG'),('Aerial','Ground','AG'),('Ground','Aerial','GA')]: protocols[k]=[]
    for qc in qcams:
        for gc in gcams:
            if qc != gc: protocols['Cam{}-Cam{}'.format(qc,gc)]=[]
    considered=Counter()
    for start in range(0,len(query),batch_size):
        scores_batch=qvec[start:start+batch_size] @ gvec.T
        for score,item in zip(scores_batch,query[start:start+batch_size]):
            path,pid,cam,view=item; same_id=meta['pid']==pid; same_cam=meta['cam']==cam
            valid=meta['name'] != os.path.basename(path); positive=same_id & ~same_cam & valid
            stats=summarize_query(item,gallery,score,meta)
            for gc in gcams:
                for label,mask in [('positive',same_id),('negative',~same_id)]:
                    values=score[valid & (meta['cam']==gc) & mask]; entry=hist['Cam{}-Cam{}-{}'.format(cam,gc,label)]
                    entry['count']+=len(values); entry['sum']+=float(values.sum(dtype=np.float64)); entry['histogram']+=np.histogram(values,bins=edges)[0]
            if stats['positive_cross_camera'] is not None:
                for key,field in [('same_camera','same_camera_negative_margin'),('cross_camera','cross_camera_negative_margin')]:
                    if stats[field] is not None: margins[key].append(stats[field])
                top.update(stats['top10_negative_by_camera']);pool.update(stats['negative_pool_by_camera']);n_top_queries+=1
                protocols['ALL'].append(stats['all']);protocols['ALL_no_same_camera'].append(stats['remove_same_camera'])
            considered['ALL']+=1; considered['ALL_no_same_camera']+=1
            for qa,ga,key in [('Aerial','Aerial','AA'),('Ground','Ground','GG'),('Aerial','Ground','AG'),('Ground','Aerial','GA')]:
                if view != qa: continue
                considered[key]+=1
                row=retrieval(score,positive,valid & ~(same_id & same_cam) & (meta['view']==ga))
                if row is not None: protocols[key].append(row)
            for gc in gcams:
                if cam == gc: continue
                key='Cam{}-Cam{}'.format(cam,gc);considered[key]+=1
                row=retrieval(score,positive,valid & (meta['cam']==gc))
                if row is not None: protocols[key].append(row)
        if start % 1024 == 0: print('queries {}/{}'.format(start,len(query)),flush=True)
    def summary(rows,key):
        return {'valid_queries':len(rows),'invalid_queries':considered[key]-len(rows), **{k:(float(np.mean([r[k] for r in rows])) if rows else None) for k in ('mAP','rank1','rank5','rank10','mINP')}}
    for entry in hist.values():
        entry['mean']=entry['sum']/entry['count'] if entry['count'] else None;del entry['sum'];entry['histogram']=entry['histogram'].tolist()
    return {'protocol':{'queries':len(query),'gallery':len(gallery),'similarity':'L2-normalized cosine','pair_weighting':'query-gallery image pairs, excluding identical filenames',
                        'matched_query_note':'ALL and ALL_no_same_camera use exactly queries with an eligible cross-camera positive; other protocols have their own valid queries',
                        'margin_reference':'maximum cross-camera same-ID similarity','top10':'top 10 negative images after duplicate removal; counts pooled over eligible queries'},
            'histogram_edges':edges.tolist(),'similarity_by_camera_pair':hist,
            'margins':{k:summarize_numbers(v) for k,v in margins.items()},
            'top10_negatives':{'queries':n_top_queries,'by_camera':dict(top),'eligible_negative_pool_by_camera':dict(pool)},
            'retrieval':{key:summary(rows,key) for key,rows in protocols.items()}}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config-file',required=True);args=parser.parse_args()
    cfg=yaml.safe_load(Path(args.config_file).read_text()); output=Path(cfg['OUTPUT']);output.mkdir(parents=True,exist_ok=True)
    for run in cfg['CHECKPOINTS']:
        result_path=output/(run['NAME']+'.json')
        if result_path.exists(): print('Skipping existing {}'.format(result_path),flush=True);continue
        ck=torch.load(run['PATH'],map_location='cpu');s=ck['settings'];s['DEVICE']=cfg['DEVICE']
        if ck['round'] != run['ROUND']: raise ValueError('Unexpected checkpoint round: '+run['PATH'])
        _,query,gallery=load_data(s); state=next(iter(ck['clients'].values())); model_cfg=make_cfg(s,state['heads.weight'].shape[0],False)
        model=build_model(model_cfg);model.backbone.load_state_dict(ck['global_backbone']);model.eval();del ck,state
        print('{} extract query={} gallery={}'.format(run['NAME'],len(query),len(gallery)),flush=True)
        qvec=extract(model,model_cfg,query,cfg['BATCH_SIZE']).numpy();gvec=extract(model,model_cfg,gallery,cfg['BATCH_SIZE']).numpy()
        del model;torch.cuda.empty_cache();print('{} analyze'.format(run['NAME']),flush=True)
        result=analyze(query,gallery,qvec,gvec,cfg['HISTOGRAM_BINS'],cfg['SCORE_BATCH_SIZE']);result['checkpoint']=run
        with result_path.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
        print('{} complete {}'.format(run['NAME'],result_path),flush=True)

if __name__=='__main__': main()
