#!/usr/bin/env python3
"""Export DPS applied-mask and update statistics as CSV and plots."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--log', required=True, help='training round_metrics.jsonl')
    p.add_argument('--output-dir', required=True)
    args = p.parse_args()
    rows = [json.loads(x) for x in Path(args.log).read_text().splitlines() if x.strip()]
    if not rows or any('dps_analysis' not in row for row in rows):
        raise ValueError('No DPS analysis metrics: train with ANALYZE_DPS: true')
    rounds = [row['round'] for row in rows]
    if rounds != list(range(1, len(rows) + 1)):
        raise ValueError('Rounds must be consecutive starting at 1')
    block_names = sorted(rows[0]['dps_analysis']['blocks'], key=lambda x: int(x.split('.')[1]))
    if any(set(r['dps_analysis']['blocks']) != set(block_names) for r in rows):
        raise ValueError('Block names changed during training')
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=False)
    with (output / 'dps_metrics.csv').open('w', newline='') as f:
        fields = ['round', 'scope', 'parameter_count', 'mask_cosine', 'mask_mae', 'aerial_mask_mean', 'ground_mask_mean', 'aerial_raw_update_l2', 'ground_raw_update_l2', 'aerial_suppressed_update_l2', 'ground_suppressed_update_l2', 'aerial_update_norm_ratio', 'ground_update_norm_ratio', 'aerial_suppression_fraction', 'ground_suppression_fraction']
        writer = csv.DictWriter(f, fields); writer.writeheader()
        for row in rows:
            d = row['dps_analysis']
            for name, v in [('backbone', d['backbone'])] + [(name, d['blocks'][name]) for name in block_names]:
                result = {key: v[key] for key in ('parameter_count','mask_cosine','mask_mae')}
                result.update(round=row['round'], scope=name)
                for view in ('Aerial', 'Ground'):
                    for key in ('mask_mean', 'raw_update_l2', 'suppressed_update_l2', 'update_norm_ratio', 'suppression_fraction'):
                        result[view.lower() + '_' + key] = v[key][view]
                writer.writerow(result)
    overall = [r['dps_analysis']['backbone'] for r in rows]
    fig, ax = plt.subplots(4, 1, figsize=(10, 12), sharex=True, constrained_layout=True)
    for i, (key, title) in enumerate((('mask_cosine','Applied mask cosine (round 1 excluded)'),('mask_mae','Applied mask MAE (round 1 excluded)'))):
        ax[i].plot(rounds, [x[key] if x[key] is not None else np.nan for x in overall], marker='o'); ax[i].set_ylabel(title)
    for view in ('Aerial', 'Ground'):
        ax[2].plot(rounds, [x['mask_mean'][view] for x in overall], marker='o', label=view)
        ax[3].plot(rounds, [x['update_norm_ratio'][view] if x['update_norm_ratio'][view] is not None else np.nan for x in overall], marker='o', label=view)
    ax[2].set_ylabel('Applied mask mean'); ax[3].set_ylabel('L2 retention ratio'); ax[2].legend(); ax[3].legend()
    for a in ax: a.grid(alpha=.25)
    ax[3].set_xlabel('Round'); fig.savefig(str(output / 'dps_backbone.png'), dpi=180); plt.close(fig)
    if block_names:
        fig, ax = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
        plots = [('mask_cosine', None, 'Applied mask cosine'), ('mask_mae', None, 'Applied mask MAE'), ('update_norm_ratio', 'Aerial', 'Aerial L2 retention'), ('update_norm_ratio', 'Ground', 'Ground L2 retention')]
        for a, (key, view, title) in zip(ax.flat, plots):
            data = []
            for name in block_names:
                values=[]
                for row in rows:
                    v=row['dps_analysis']['blocks'][name][key]
                    if view: v=v[view]
                    values.append(np.nan if v is None else v)
                data.append(values)
            image = a.imshow(np.asarray(data), aspect='auto', interpolation='nearest', cmap='viridis')
            a.set_title(title); a.set_xlabel('Round'); a.set_ylabel('Transformer block')
            a.set_yticks(range(len(block_names))); a.set_yticklabels([n.split('.')[1] for n in block_names]); a.set_xticks(range(len(rounds))); a.set_xticklabels(rounds, fontsize=7)
            fig.colorbar(image, ax=a)
        fig.savefig(str(output / 'dps_blocks.png'), dpi=180); plt.close(fig)
    print('Wrote {} rounds and {} block groups to {}'.format(len(rows), len(block_names), output))


if __name__ == '__main__': main()
