#!/usr/bin/env python3
"""Compare global and view-specific personalized ReID feature spaces."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch
import yaml
from sklearn.manifold import TSNE
from fastreid.federated.data import load_data
from fastreid.federated.feature_space import select_test_samples, cross_view_metrics
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.eval_fl import extract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-file', required=True)
    args = parser.parse_args()
    with open(args.config_file) as f: c = yaml.safe_load(f)
    methods = [('fedavg_global', 'FedAvg · Global', c['FEDAVG_GLOBAL'], 'global'),
               ('fedavg_ft', 'FedAvg · Personalized', c['FEDAVG_FT'], 'local'),
               ('dwa_global', 'DWA · Global', c['DWA_GLOBAL'], 'global'),
               ('dwa_ft', 'DWA · Personalized', c['DWA_FT'], 'local')]
    out = Path(c['OUTPUT'])
    if out.exists(): raise FileExistsError('Choose a new OUTPUT directory: {}'.format(out))
    for _, _, path, _ in methods:
        if not Path(path).is_file(): raise FileNotFoundError(path)
    # Check training data provenance before creating output.
    reference_settings, reference_ids, sizes = None, None, None
    for name, _, path, mode in methods:
        checkpoint = torch.load(path, map_location='cpu')
        settings = checkpoint['settings']
        if mode == 'global' and checkpoint.get('global_backbone') is None: raise ValueError('{} has no global backbone'.format(name))
        if mode == 'local' and 'personalization' not in checkpoint: raise ValueError('{} is not a fine-tuning checkpoint'.format(name))
        if mode == 'local':
            expected = c['FEDAVG_GLOBAL'] if name == 'fedavg_ft' else c['DWA_GLOBAL']
            if Path(checkpoint['personalization']['SOURCE']).resolve() != Path(expected).resolve():
                raise ValueError('{} was not fine-tuned from {}'.format(name, expected))
        keys = ('DATASET','DATA_ROOT','VDT_CONFIG','SEED','BATCH_SIZE','INSTANCES','ROUNDS','LOCAL_EPOCHS','LR','VAL_FRACTION','TOY_IDS')
        comparable = {key: settings.get(key) for key in keys}
        if reference_settings is None:
            reference_settings, reference_ids, sizes = comparable, set(checkpoint['train_ids']), checkpoint['sizes']
            source_settings = settings.copy()
        elif comparable != reference_settings or set(checkpoint['train_ids']) != reference_ids or checkpoint['sizes'] != sizes:
            raise ValueError('{} uses different training configuration, IDs or client sizes'.format(name))
        del checkpoint
    train, query, gallery = load_data(source_settings)
    selected = select_test_samples(query + gallery, int(c['NUM_IDS']), int(c['MAX_IMAGES_PER_VIEW']), int(c['MIN_IMAGES_PER_VIEW']), int(c['SAMPLE_SEED']))
    labels = np.array([item[1] for item in selected]); views = np.array([item[3] for item in selected])
    if set(labels) & reference_ids: raise ValueError('Selected test IDs overlap training IDs')
    if len(selected) <= float(c['TSNE_PERPLEXITY']): raise ValueError('t-SNE perplexity must be smaller than the sample count')
    out.mkdir(parents=True)
    manifest = {'split': 'official test query + gallery, duplicate basenames removed', 'config': c,
                'selected_ids': [int(x) if isinstance(x, (int, np.integer)) else str(x) for x in sorted(set(labels), key=str)],
                'samples': [{'path': x[0], 'id': int(x[1]) if isinstance(x[1], (int, np.integer)) else str(x[1]), 'camera': int(x[2]), 'view': x[3]} for x in selected],
                'feature': 'L2-normalized pre-neck (global feature minus view feature), same as tools/eval_fl.py',
                'local_routing': 'Aerial images use Aerial model; Ground images use Ground model',
                'tsne': 'independently fitted per panel; axes and distances are not comparable across panels',
                'metrics': 'pair-weighted cosine means; centroid distance is equal-ID mean Euclidean distance between means of L2-normalized embeddings'}
    with (out / 'manifest.json').open('x') as f: json.dump(manifest, f, indent=2, ensure_ascii=False)
    features, metrics, coords = {}, {}, {}
    for name, title, path, mode in methods:
        print('Extracting {} from {}'.format(name, path), flush=True)
        ckpt = torch.load(path, map_location='cpu'); settings = ckpt['settings'].copy(); settings['DEVICE'] = c['DEVICE']
        result = [None] * len(selected)
        for view in ('Aerial', 'Ground'):
            inds = [i for i, item in enumerate(selected) if item[3] == view]
            state = ckpt['clients'][view]
            cfg = make_cfg(settings, state['heads.weight'].shape[0], False)
            model = build_model(cfg); model.load_state_dict(state)
            if mode == 'global': model.backbone.load_state_dict(ckpt['global_backbone'])
            model.eval()
            vectors = extract(model, cfg, [selected[i] for i in inds], int(c['BATCH_SIZE'])).numpy()
            for i, vector in zip(inds, vectors): result[i] = vector
            del model
            if torch.cuda.is_available() and str(c['DEVICE']).startswith('cuda'): torch.cuda.empty_cache()
        x = np.stack(result)
        features[name] = x
        metrics[name] = cross_view_metrics(x, labels, views)
        print('{} metrics: {}'.format(name, metrics[name]), flush=True)
        coords[name] = TSNE(n_components=2, perplexity=float(c['TSNE_PERPLEXITY']), n_iter=int(c['TSNE_ITERATIONS']),
                            random_state=int(c['TSNE_SEED']), init='random', learning_rate=200.0).fit_transform(x)
        del ckpt
    np.savez_compressed(str(out / 'features.npz'), labels=labels, views=views, **features)
    np.savez_compressed(str(out / 'tsne_coordinates.npz'), labels=labels, views=views, **coords)
    with (out / 'metrics.json').open('x') as f: json.dump(metrics, f, indent=2, allow_nan=False)
    with (out / 'metrics.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['method'] + list(next(iter(metrics.values())).keys()));writer.writeheader()
        for key, value in metrics.items(): writer.writerow(dict(method=key, **value))
    ids = sorted(set(labels), key=str); cmap = plt.get_cmap('tab20')
    colors = {pid: cmap(i / max(1, len(ids) - 1)) for i, pid in enumerate(ids)}
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), constrained_layout=True)
    for ax, (name, title, _, _) in zip(axes.flat, methods):
        xy = coords[name]
        for pid in ids:
            for view, marker in [('Aerial', 'o'), ('Ground', '^')]:
                mask = (labels == pid) & (views == view)
                ax.scatter(xy[mask,0], xy[mask,1], c=[colors[pid]], marker=marker, s=34, alpha=.85, edgecolors='black', linewidths=.25)
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    handles = [Line2D([0],[0],marker='o',linestyle='',color=colors[pid],label=str(pid),markersize=7) for pid in ids]
    handles += [Line2D([0],[0],marker=m,linestyle='',color='gray',label=v,markersize=7) for v,m in [('Aerial','o'),('Ground','^')]]
    fig.legend(handles=handles, loc='lower center', ncol=min(6,len(handles)), bbox_to_anchor=(.5,-.025), fontsize=9)
    fig.suptitle('t-SNE on the same official-test images (independent projection per panel)', fontsize=15)
    fig.savefig(str(out / 'tsne_four_models.png'), dpi=200, bbox_inches='tight'); plt.close(fig)
    print('Results written to {}'.format(out), flush=True)


if __name__ == '__main__': main()
