#!/usr/bin/env python3
"""Batched camera evaluation with the same exclusions as eval_camera_fl.py."""
import argparse
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import torch
from fastreid.federated.data import load_data, camera_label
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.eval_camera_fl import extract


def compute(query, gallery, qvec, gvec, dataset, batch_size=32):
    gp = np.asarray([x[1] for x in gallery]); gc = np.asarray([x[2] for x in gallery])
    gv = np.asarray([x[3] for x in gallery]); gn = np.asarray([os.path.basename(x[0]) for x in gallery])
    cameras = sorted(set(x[2] for x in query))
    gallery_cameras = sorted(set(x[2] for x in gallery))
    views = [('Aerial', 'Aerial', 'AA'), ('Ground', 'Ground', 'GG'), ('Aerial', 'Ground', 'AG'), ('Ground', 'Aerial', 'GA')]
    pairs = [(a, b, '{}-{}'.format(camera_label(a, dataset), camera_label(b, dataset))) for a in cameras for b in gallery_cameras if a != b]
    rows = {'overall': []}; totals = {'overall': len(query)}
    for a,b,k in views:
        rows[k] = []; totals[k] = sum(x[3] == a for x in query)
    for a,b,k in pairs:
        rows[k] = []; totals[k] = sum(x[2] == a for x in query)
    for start in range(0, len(query), batch_size):
        distances = 1.0 - qvec[start:start+batch_size] @ gvec.T
        for dist, (path, pid, cam, view) in zip(distances, query[start:start+batch_size]):
            valid = (gn != os.path.basename(path)) & ~((gp == pid) & (gc == cam))
            selections = [('overall', valid)]
            selections.extend((k, valid & (gv == b)) for a,b,k in views if view == a)
            selections.extend((k, valid & (gc == b)) for a,b,k in pairs if cam == a)
            for key, keep in selections:
                indices = np.flatnonzero(keep)
                order = indices[np.argsort(dist[indices])]
                positions = np.flatnonzero(gp[order] == pid)
                if positions.size:
                    n = len(positions)
                    rows[key].append((int(positions[0] + 1), float(np.mean(np.arange(1, n+1)/(positions+1))), float(n/(positions[-1]+1))))
        if start % 1024 == 0: print('queries {}/{}'.format(start, len(query)), flush=True)
    def summary(key):
        values = np.asarray(rows[key]); count = len(values)
        out = {'valid_queries': count, 'invalid_queries': totals[key]-count}
        for k in (1,5,10): out['rank{}'.format(k)] = float(np.mean(values[:,0] <= k)) if count else None
        out['mAP'] = float(np.mean(values[:,1])) if count else None
        out['mINP'] = float(np.mean(values[:,2])) if count else None
        return out
    return {'split': 'official_test', 'models': 'global', 'exclude_same_camera': True, 'overall': summary('overall'),
            'camera_pairs': {k: summary(k) for _,_,k in pairs}, 'view_protocols': {k: summary(k) for _,_,k in views}}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--checkpoint', required=True); parser.add_argument('--output', required=True); parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location='cpu'); s = checkpoint['settings']
    if checkpoint['global_backbone'] is None: raise ValueError('Expected global backbone')
    _, query, gallery = load_data(s)
    client = next(iter(checkpoint['clients'].values())); cfg = make_cfg(s, client['heads.weight'].shape[0], False)
    model = build_model(cfg); model.backbone.load_state_dict(checkpoint['global_backbone']); model.eval()
    image_format = 'RGB' if s['DATASET'] == 'cp2108' else None
    print('Extracting {} queries and {} gallery images'.format(len(query), len(gallery)), flush=True)
    qvec = extract(model, cfg, query, args.batch_size, image_format).numpy()
    gvec = extract(model, cfg, gallery, args.batch_size, image_format).numpy()
    print('Computing retrieval metrics', flush=True)
    result = compute(query, gallery, qvec, gvec, s['DATASET'])
    with Path(args.output).open('x') as f: json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result['overall'], indent=2), flush=True)

if __name__ == '__main__': main()
