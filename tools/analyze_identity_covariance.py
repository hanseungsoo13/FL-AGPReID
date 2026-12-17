#!/usr/bin/env python3
"""Compare sampled intra-ID difference and inter-ID centroid covariance spectra."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import yaml
from fastreid.federated.identity_analysis import sample_pairs


def summarize(matrix):
    matrix = matrix - matrix.mean(dim=0, keepdim=True)
    covariance = matrix.T @ matrix / max(1, len(matrix) - 1)
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp(min=0).flip(0).cpu().numpy()
    total = float(eigenvalues.sum())
    probability = eigenvalues / total if total else eigenvalues
    nonzero = probability[probability > 0]
    return {'trace': total, 'top10_fraction': float(probability[:10].sum()),
            'effective_rank': float(np.exp(-np.sum(nonzero * np.log(nonzero)))),
            'eigenvalues': eigenvalues.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-file', required=True)
    args = parser.parse_args()
    with open(args.config_file) as f:
        cfg = yaml.safe_load(f)
    arrays = {}; labels = views = None
    for name, path in cfg['FEATURES'].items():
        with np.load(path) as data:
            if labels is None:
                labels, views = data['labels'], data['views']
            elif not np.array_equal(labels, data['labels']) or not np.array_equal(views, data['views']):
                raise ValueError('Feature order differs')
            x = data['features'].astype(np.float32)
            arrays[name] = x / np.linalg.norm(x, axis=1, keepdims=True)
    arrays['ensemble'] = np.concatenate([arrays['aerial'], arrays['ground']], axis=1) / np.sqrt(2.)
    pairs = sample_pairs(labels, views, cfg['COVARIANCE_PAIRS'], cfg['SEED'])
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    result = {'protocol': {'split': 'official test, exploratory', 'pair_count': cfg['COVARIANCE_PAIRS'],
                           'same_view_intra': 'covariance of sampled same-view same-ID feature differences',
                           'cross_view_intra': 'covariance of sampled aerial-minus-ground same-ID differences',
                           'inter_id': 'covariance of per-ID centroids, equal ID weighting',
                           'note': 'features L2 normalized; pair weighting differs from equal-ID weighting', 'seed': cfg['SEED']}, 'models': {}}
    for name, features in arrays.items():
        x = torch.from_numpy(features).to(cfg['DEVICE'])
        model_stats = {}
        for category, label in [('same_positive', 'same_view_intra'), ('cross_positive', 'cross_view_intra')]:
            i, j = pairs[category]
            model_stats[label] = summarize(x[i] - x[j])
        index = torch.from_numpy(inverse).long().to(cfg['DEVICE'])
        centroid = torch.zeros((len(counts), x.shape[1]), device=cfg['DEVICE'])
        centroid.index_add_(0, index, x)
        centroid /= torch.as_tensor(counts, dtype=x.dtype, device=cfg['DEVICE']).unsqueeze(1)
        model_stats['inter_id'] = summarize(centroid)
        result['models'][name] = model_stats
        print('Covariance:', name, flush=True)
        del x, centroid
    path = Path(cfg['OUTPUT']) / 'covariance_spectra.json'
    with path.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print('Covariance analysis complete:', path, flush=True)


if __name__ == '__main__':
    main()
