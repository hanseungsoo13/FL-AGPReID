#!/usr/bin/env python3
"""Fit feature centering on official training images and evaluate on test."""
import argparse
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.federated.evaluation import retrieval_metrics
from fastreid.modeling import build_model
from tools.eval_fl import extract


def main(settings):
    out = Path(settings['OUTPUT'])
    if out.exists(): raise FileExistsError(out)
    checkpoint = torch.load(settings['CHECKPOINT'], map_location='cpu')
    cfg_settings = checkpoint['settings'].copy()
    cfg_settings['DEVICE'] = settings['DEVICE']
    train, query, gallery = load_data(cfg_settings)
    state = checkpoint['clients']['Aerial']
    cfg = make_cfg(cfg_settings, state['heads.weight'].shape[0], False)
    model = build_model(cfg); model.load_state_dict(state)
    model.backbone.load_state_dict(checkpoint['global_backbone']); model.eval()
    print('Extracting {} official training features'.format(len(train)), flush=True)
    train_f = extract(model, cfg, train, settings['BATCH_SIZE'])
    del model
    views = np.asarray([x[3] for x in train])
    mean = train_f.mean(0)
    means = {v: train_f[torch.from_numpy(views == v)].mean(0) for v in ('Aerial', 'Ground')}
    centered = train_f - mean
    covariance = centered.T @ centered / len(centered)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    components = torch.flip(eigenvectors[:, -5:], dims=[1])
    print('Fit completed. Top-5 explained variance:', (eigenvalues[-5:].flip(0) / eigenvalues.sum()).tolist(), flush=True)
    with open(settings['TEST_MANIFEST']) as f: samples = json.load(f)['samples']
    with np.load(settings['TEST_FEATURES']) as data:
        if not np.array_equal(data['labels'], np.asarray([x['id'] for x in samples])) or not np.array_equal(data['views'], np.asarray([x['view'] for x in samples])):
            raise ValueError('Test features do not match manifest')
        test = torch.from_numpy(data['features'].astype(np.float32))
    names = [os.path.basename(x['path']) for x in samples]
    if len(names) != len(set(names)): raise ValueError('Duplicate manifest filenames')
    lookup = {name: i for i, name in enumerate(names)}
    try:
        qidx = [lookup[os.path.basename(x[0])] for x in query]
        gidx = [lookup[os.path.basename(x[0])] for x in gallery]
    except KeyError as e: raise ValueError('Missing official test image: {}'.format(e))
    test_views = np.asarray([x['view'] for x in samples])
    techniques = ['original', 'global_mean', 'view_mean', 'top1_pc', 'top5_pc']
    result = {'checkpoint': settings['CHECKPOINT'], 'fit_split': 'official train', 'test_split': 'official test',
              'train_images': len(train), 'fit_view_counts': {v: int(sum(views == v)) for v in means},
              'definition': 'Input features L2-normalized; PCA on global mean-centered train features. PC methods subtract global train mean then remove projection and normalize.',
              'top5_explained_variance_ratio': (eigenvalues[-5:].flip(0) / eigenvalues.sum()).tolist(), 'methods': {}}
    out.mkdir(parents=True)
    for method in techniques:
        if method == 'original': transformed = test
        elif method == 'view_mean':
            transformed = test.clone()
            for v in means: transformed[torch.from_numpy(test_views == v)] -= means[v]
            transformed = F.normalize(transformed, dim=1)
        else:
            transformed = test - mean
            if method.startswith('top'):
                k = 1 if method == 'top1_pc' else 5
                transformed = transformed - (transformed @ components[:, :k]) @ components[:, :k].T
            transformed = F.normalize(transformed, dim=1)
        protocols = {}
        for qv, gv, label in (('Aerial', 'Aerial', 'AA'), ('Ground', 'Ground', 'GG'), ('Aerial', 'Ground', 'AG'), ('Ground', 'Aerial', 'GA')):
            q = [(item, idx) for item, idx in zip(query, qidx) if item[3] == qv]
            g = [(item, idx) for item, idx in zip(gallery, gidx) if item[3] == gv]
            gt = transformed[[idx for _, idx in g]]; gi = [item for item, _ in g]
            rows = [retrieval_metrics((1 - torch.mv(gt, transformed[idx])).numpy()[None, :], [item], gi) for item, idx in q]
            valid = sum(r['valid_queries'] for r in rows)
            protocols[label] = {'valid_queries': valid, 'invalid_queries': len(q)-valid,
                                'mAP': sum(r['mAP'] for r in rows if r['valid_queries']) / valid if valid else None,
                                'rank1': sum(r['rank1'] for r in rows if r['valid_queries']) / valid if valid else None}
        result['methods'][method] = {'protocols': protocols, 'same_mAP': (protocols['AA']['mAP']+protocols['GG']['mAP'])/2,
                                     'cross_mAP': (protocols['AG']['mAP']+protocols['GA']['mAP'])/2}
        print(method, result['methods'][method], flush=True)
        with (out / 'results.json').open('w') as f: json.dump(result, f, indent=2, allow_nan=False)
    np.savez_compressed(str(out / 'train_statistics.npz'), global_mean=mean.numpy(), aerial_mean=means['Aerial'].numpy(), ground_mean=means['Ground'].numpy(), components=components.numpy(), eigenvalues=eigenvalues.numpy())
    print('Done:', out, flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--config-file', required=True)
    with open(p.parse_args().config_file) as f: main(yaml.safe_load(f))
