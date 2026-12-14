#!/usr/bin/env python3
"""Plot DWA weights and last-training-batch improvements against FedAvg."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dwa-log', required=True)
    parser.add_argument('--fedavg-checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.dwa_log).read_text().splitlines() if line.strip()]
    if not rows: raise ValueError('DWA log is empty')
    checkpoint = torch.load(args.fedavg_checkpoint, map_location='cpu')
    sizes = checkpoint['sizes']
    n = sum(sizes.values())
    views = ('Aerial', 'Ground')
    rounds = [r['round'] for r in rows]
    if rounds != list(range(1, len(rows) + 1)): raise ValueError('DWA rounds are not consecutive')
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True, constrained_layout=True)
    colors = {'Aerial': 'tab:blue', 'Ground': 'tab:orange'}
    data = []
    for r in rows:
        row = {'round': r['round'], 'equal_weight': 0.5, 'fedavg_aerial_weight': sizes['Aerial'] / n, 'fedavg_ground_weight': sizes['Ground'] / n}
        for view in views:
            x = r['clients'][view]
            row[view + '_weight'] = x['weight']
            row[view + '_delta_map'] = x['after']['mAP'] - x['before']['mAP']
            row[view + '_delta_accuracy'] = x['after']['accuracy'] - x['before']['accuracy']
            row[view + '_score'] = x['score']
        data.append(row)
    for view in views:
        color = colors[view]
        axes[0].plot(rounds, [r[view + '_weight'] for r in data], marker='o', color=color, label='DWA ' + view)
        axes[0].axhline(sizes[view] / n, color=color, linestyle='--', label='FedAvg ' + view)
        axes[1].plot(rounds, [r[view + '_delta_map'] for r in data], marker='o', color=color, label=view)
        axes[2].plot(rounds, [r[view + '_delta_accuracy'] for r in data], marker='o', color=color, label=view)
    axes[0].axhline(0.5, color='black', linestyle=':', linewidth=1.6, label='FedAvg Equal (both clients)')
    for ax, ylabel in zip(axes, ('Aggregation weight', 'Batch mAP change', 'Batch accuracy change')):
        ax.set_ylabel(ylabel); ax.grid(alpha=0.25); ax.legend(ncol=2)
    axes[1].axhline(0, color='gray', linewidth=0.7)
    axes[2].axhline(0, color='gray', linewidth=0.7)
    axes[0].set_title('FedAvg, Equal and DWA aggregation; DWA last training minibatch improvements')
    axes[2].set_xlabel('Round')
    fig.savefig(str(out / 'dwa_weights_and_improvements.png'), dpi=180)
    plt.close(fig)
    with (out / 'rounds.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    for view in views:
        weights = [r[view + '_weight'] for r in data]
        print('{} FedAvg={:.4f} DWA mean={:.4f} min={:.4f} max={:.4f}'.format(view, sizes[view] / n, sum(weights) / len(weights), min(weights), max(weights)))
    print('rounds={}, output={}'.format(len(rows), out))


if __name__ == '__main__': main()
