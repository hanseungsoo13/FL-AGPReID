#!/usr/bin/env python3
"""Plot sampled cosine distributions with a readable zoom near one."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml
from fastreid.federated.identity_analysis import sample_pairs


def normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-file', required=True)
    args = parser.parse_args()
    with open(args.config_file) as f:
        config = yaml.safe_load(f)
    features = {}
    labels = views = None
    for name, path in config['FEATURES'].items():
        with np.load(path) as data:
            if labels is None:
                labels, views = data['labels'], data['views']
            elif not np.array_equal(labels, data['labels']) or not np.array_equal(views, data['views']):
                raise ValueError('Feature order differs')
            features[name] = normalize(data['features'].astype(np.float32))
    features['ensemble'] = normalize(np.concatenate([features['aerial'], features['ground']], axis=1))
    pairs = sample_pairs(labels, views, config['PAIR_SAMPLES'], config['SEED'])
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    categories = [('same_positive', 'Same-view positive'), ('same_negative', 'Same-view negative'),
                  ('cross_positive', 'Cross-view positive'), ('cross_negative', 'Cross-view negative')]
    for ax, (category, title) in zip(axes.flat, categories):
        left, right = pairs[category]
        for name, x in features.items():
            # Pretrained CLS values mostly lie outside this zoom; the full-range
            # plot produced by analyze_identity_features includes that model.
            if name == 'pretrained_vit_cls':
                continue
            similarity = np.einsum('ij,ij->i', x[left], x[right])
            hist, edges = np.histogram(similarity, bins=400, range=(-1, 1), density=True)
            ax.plot((edges[:-1] + edges[1:]) / 2, hist, label=name)
        ax.set(title=title, xlabel='Cosine similarity (zoomed)', ylabel='Density', xlim=(.5, 1))
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = Path(config['OUTPUT'])
    fig.savefig(str(out / 'similarity_distributions_zoom.png'), dpi=200)
    fig.savefig(str(out / 'similarity_distributions_zoom.pdf'))
    print('Saved zoomed similarity distribution plot:', out, flush=True)


if __name__ == '__main__':
    main()
