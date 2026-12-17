#!/usr/bin/env python3
"""Compare independent and global embeddings on the same official-test images."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from fastreid.federated.identity_analysis import linear_cka, sample_pairs


def normalize(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norm == 0) or not np.isfinite(x).all():
        raise ValueError('Invalid embeddings')
    return x / norm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-file', required=True)
    args = parser.parse_args()
    with open(args.config_file) as f:
        cfg = yaml.safe_load(f)
    output = Path(cfg['OUTPUT'])
    output.mkdir(parents=True, exist_ok=True)
    with open(cfg['MANIFEST']) as f:
        samples = json.load(f)['samples']
    items = [(x['path'], int(x['id']), int(x['camera']), x['view']) for x in samples]
    labels = np.array([x[1] for x in items]); views = np.array([x[3] for x in items])
    embeddings = {}
    for name, path in cfg['FEATURES'].items():
        with np.load(path) as data:
            if not np.array_equal(data['labels'], labels) or not np.array_equal(data['views'], views):
                raise ValueError('Feature rows differ from manifest: ' + name)
            embeddings[name] = normalize(data['features'].astype(np.float32))
        print('Loaded', name, embeddings[name].shape, flush=True)
    embeddings['ensemble'] = normalize(np.concatenate((embeddings['aerial'], embeddings['ground']), axis=1))
    pairs = sample_pairs(labels, views, cfg['PAIR_SAMPLES'], cfg['SEED'])
    groups = GroupShuffleSplit(n_splits=1, test_size=.3, random_state=cfg['SEED'])
    train_idx, test_idx = next(groups.split(labels, groups=labels))
    cka_idx = np.random.RandomState(cfg['SEED']).choice(len(labels), size=min(cfg['CKA_SAMPLES'], len(labels)), replace=False)
    target = (views == 'Aerial').astype(int)
    id_groups = {}
    for pid in np.unique(labels):
        a = np.flatnonzero((labels == pid) & (views == 'Aerial'))
        g = np.flatnonzero((labels == pid) & (views == 'Ground'))
        if len(a) and len(g):
            id_groups[pid] = (a, g)
    results = {'protocol': {'split': 'official test query+gallery; unique filenames; all IDs',
                            'images': len(items), 'identities': len(np.unique(labels)),
                            'both_view_identities_for_centroid': len(id_groups), 'seed': cfg['SEED'],
                            'probe': '70/30 identity-disjoint split within official test; exploratory',
                            'pair_sampling': 'uniform ordered pairs within each category, sampled with replacement',
                            'pair_samples_per_category': cfg['PAIR_SAMPLES'], 'cka_samples': len(cka_idx)},
               'models': {}, 'cka': {}, 'similarity_correlation': {}}
    distributions = {}
    for name, x in embeddings.items():
        stats = {}; distributions[name] = {}
        for category, (left, right) in pairs.items():
            sim = np.einsum('ij,ij->i', x[left], x[right])
            distributions[name][category] = sim
            stats[category] = {'mean': float(sim.mean()), 'std': float(sim.std()),
                               'q05': float(np.quantile(sim, .05)), 'q95': float(np.quantile(sim, .95))}
        stats['cross_view_margin_mean'] = stats['cross_positive']['mean'] - stats['cross_negative']['mean']
        stats['view_centroid_distance'] = float(np.linalg.norm(x[target == 1].mean(0) - x[target == 0].mean(0)))
        stats['same_id_centroid_distance'] = float(np.mean([np.linalg.norm(x[a].mean(0) - x[g].mean(0)) for a, g in id_groups.values()]))
        scaler = StandardScaler().fit(x[train_idx])
        classifier = LogisticRegression(C=1.0, class_weight='balanced', solver='liblinear', max_iter=200, random_state=cfg['SEED'])
        classifier.fit(scaler.transform(x[train_idx]), target[train_idx])
        predicted = classifier.predict(scaler.transform(x[test_idx]))
        stats['view_probe'] = {'accuracy': float(accuracy_score(target[test_idx], predicted)),
                               'balanced_accuracy': float(balanced_accuracy_score(target[test_idx], predicted)),
                               'train_ids': int(len(set(labels[train_idx]))), 'test_ids': int(len(set(labels[test_idx]))),
                               'train_images': len(train_idx), 'test_images': len(test_idx)}
        results['models'][name] = stats
        print('Pair statistics and view probe:', name, flush=True)
    names = list(embeddings)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            key = a + '__' + b
            results['cka'][key] = linear_cka(embeddings[a][cka_idx], embeddings[b][cka_idx])
            # The same sampled cross-view positive/negative pairs are used for both models.
            av = np.concatenate([distributions[a][x] for x in ('cross_positive', 'cross_negative')])
            bv = np.concatenate([distributions[b][x] for x in ('cross_positive', 'cross_negative')])
            results['similarity_correlation'][key] = float(np.corrcoef(av, bv)[0, 1])
            print('CKA:', key, results['cka'][key], flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    cats = [('same_positive', 'Same-view positive'), ('same_negative', 'Same-view negative'),
            ('cross_positive', 'Cross-view positive'), ('cross_negative', 'Cross-view negative')]
    for ax, (category, title) in zip(axes.flat, cats):
        for name, values in distributions.items():
            hist, edges = np.histogram(values[category], bins=100, range=(-1, 1), density=True)
            centers = (edges[:-1] + edges[1:]) / 2
            ax.plot(centers, hist, label=name)
        ax.set(title=title, xlabel='Cosine similarity', ylabel='Density'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(str(output / 'similarity_distributions.png'), dpi=200); plt.close(fig)
    with (output / 'feature_analysis.json').open('x') as f:
        json.dump(results, f, indent=2, allow_nan=False)
    print('Feature analysis complete', output, flush=True)


if __name__ == '__main__':
    main()
