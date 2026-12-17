#!/usr/bin/env python3
"""Plot official-test mAP from the saved per-round and per-epoch evaluations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def metrics(path):
    with open(path) as f:
        protocols = json.load(f)['protocols']
    return (50 * (protocols['AA']['mAP'] + protocols['GG']['mAP']),
            50 * (protocols['AG']['mAP'] + protocols['GA']['mAP']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, help='Directory containing the five curve run directories')
    parser.add_argument('--fedavg-baseline', required=True)
    parser.add_argument('--dwa-baseline', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root, output = Path(args.root), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key, label in [('fedavg', 'FedAvg'), ('equal', 'FedAvg Equal'), ('dwa', 'DWA')]:
        directory = root / ('curve_round_%s_seed42_20261215' % key)
        values = [metrics(directory / ('round_%02d.json' % r))[1] for r in range(1, 21)]
        ax.plot(range(1, 21), values, marker='o', markersize=3, label=label)
    ax.set(xlabel='Communication round', ylabel='Cross-view mAP (%)', xticks=[1, 5, 10, 15, 20])
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(str(output / 'federated_cross_view.png'), dpi=250)
    fig.savefig(str(output / 'federated_cross_view.pdf')); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key, label, initial in [('fedavg', 'FedAvg', args.fedavg_baseline), ('dwa', 'DWA', args.dwa_baseline)]:
        directory = root / ('curve_ft_%s_seed42_20261215' % key)
        vals = [metrics(initial)] + [metrics(directory / ('epoch_%02d.json' % e)) for e in range(1, 11)]
        for index, ax in enumerate(axes):
            ax.plot(range(11), [v[index] for v in vals], marker='o', markersize=3, label=label)
    for ax, title in zip(axes, ['Same-view mAP', 'Cross-view mAP']):
        ax.set(xlabel='Fine-tuning epoch', ylabel='mAP (%)', title=title, xticks=[0, 2, 4, 6, 8, 10])
        ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(str(output / 'personalization.png'), dpi=250)
    fig.savefig(str(output / 'personalization.pdf')); plt.close(fig)


if __name__ == '__main__':
    main()
