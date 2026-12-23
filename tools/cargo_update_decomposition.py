#!/usr/bin/env python3
"""Decompose a two-client FedAvg update and evaluate controlled interventions."""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
import yaml
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.eval_camera_fl import extract
from tools.eval_camera_fl_fast import compute


def split_update(a, b, wa, wb):
    same = ((a > 0) & (b > 0)) | ((a < 0) & (b < 0))
    conflict = ((a > 0) & (b < 0)) | ((a < 0) & (b > 0))
    u = a * wa + b * wb
    return torch.where(same, u, torch.zeros_like(u)), torch.where(conflict, u, torch.zeros_like(u)), torch.where(~(same | conflict), u, torch.zeros_like(u))


def rescale(x, target):
    n = float(torch.norm(x))
    if n == 0:
        if target == 0: return x.clone()
        raise ValueError('Cannot rescale a zero update')
    return x * (target / n)


def layer_name(key):
    bits = key.split('.')
    return '.'.join(bits[:2]) if bits[0] == 'blocks' else bits[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config-file', required=True); args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config_file).read_text())
    base = torch.load(cfg['BASE_CHECKPOINT'], map_location='cpu')
    trained = torch.load(cfg['UPDATE_CHECKPOINT'], map_location='cpu')
    assert trained['round'] == base['round'] + 1
    assert set(trained['clients']) == {'Aerial', 'Ground'}
    weights = {n: trained['sizes'][n] / sum(trained['sizes'].values()) for n in ('Aerial','Ground')}
    b = base['global_backbone']; post = trained['global_backbone']
    client = {n: {k[len('backbone.'):]: v for k,v in trained['clients'][n].items() if k.startswith('backbone.')} for n in weights}
    stats = defaultdict(lambda: [0.,0.,0.,0,0,0])
    norms = [0.,0.,0.,0.]; max_error = 0.
    for key,x in b.items():
        if not x.is_floating_point(): continue
        a = client['Aerial'][key].float()-x.float(); g = client['Ground'][key].float()-x.float()
        same, conflict, neutral = split_update(a,g,weights['Aerial'],weights['Ground'])
        z = same+conflict+neutral
        max_error = max(max_error,float((x.float()+z-post[key].float()).abs().max()))
        for i,v in enumerate((z,same,conflict,neutral)): norms[i] += float(torch.sum(v.double()**2))
        entry=stats[layer_name(key)]
        entry[0]+=float(torch.sum(a.double()*g.double())); entry[1]+=float(torch.sum(a.double()**2)); entry[2]+=float(torch.sum(g.double()**2))
        entry[3]+=int((((a>0)&(g>0))|((a<0)&(g<0))).sum())
        entry[4]+=int((((a>0)&(g<0))|((a<0)&(g>0))).sum()); entry[5]+=a.numel()
    norms=[math.sqrt(v) for v in norms]
    if max_error > 2e-6: raise ValueError('Aggregation mismatch: {}'.format(max_error))
    if min(norms[1:3]) == 0: raise ValueError('Cannot normalize a zero component')
    layer={k:{'cosine': v[0]/math.sqrt(v[1]*v[2]) if v[1]*v[2] else None,'aerial_norm':math.sqrt(v[1]),'ground_norm':math.sqrt(v[2]),'same_coordinates':v[3],'conflict_coordinates':v[4],'coordinates':v[5]} for k,v in stats.items()}
    result={'base_round':base['round'],'reconstructed_round':trained['round'],'note':'Fresh resumed round: RNG and sampler state are not restored. Coordinate sign masks are not a layerwise or causal attribution.','weights':weights,'update_norms':dict(zip(('fedavg','same_sign','opposite_sign','zero_neutral'),norms)),'max_aggregation_error':max_error,'layers':layer,'retrieval':{}}
    s=dict(trained['settings']); s['DEVICE']=cfg['DEVICE']; _,query,gallery=load_data(s)
    cls=next(iter(trained['clients'].values()))['heads.weight'].shape[0]; model_cfg=make_cfg(s,cls,False)
    model=build_model(model_cfg); model.eval()
    out=Path(cfg['OUTPUT']);out.mkdir(parents=True,exist_ok=True)
    for variant in ('base','fedavg','same_raw','opposite_raw','same_equal_norm','opposite_equal_norm'):
        print('Evaluating',variant,flush=True)
        state={}
        for key,x in b.items():
            if not x.is_floating_point() or variant=='base': state[key]=x; continue
            if variant=='fedavg': state[key]=post[key]; continue
            a=client['Aerial'][key].float()-x.float();g=client['Ground'][key].float()-x.float()
            same,conflict,_=split_update(a,g,weights['Aerial'],weights['Ground'])
            update=same if variant.startswith('same') else conflict
            if variant.endswith('equal_norm'): update=update*(norms[0]/norms[1 if variant.startswith('same') else 2])
            state[key]=x+update
        model.backbone.load_state_dict(state);del state
        q=extract(model,model_cfg,query,cfg['BATCH_SIZE']).numpy(); g=extract(model,model_cfg,gallery,cfg['BATCH_SIZE']).numpy()
        result['retrieval'][variant]=compute(query,gallery,q,g,s['DATASET'],cfg['SCORE_BATCH_SIZE'])
        target=out/(variant+'.json')
        target.write_text(json.dumps(result,indent=2,allow_nan=False))
        print('Complete',variant,result['retrieval'][variant]['overall'],flush=True)
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__ == '__main__': main()
