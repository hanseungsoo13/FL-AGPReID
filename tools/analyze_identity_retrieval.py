#!/usr/bin/env python3
"""Per-query margins and ensemble retrieval on the common eligible test images."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import yaml
from fastreid.federated.data import cargo_split
from fastreid.federated.identity_analysis import retrieval_diagnostics


def normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-file', required=True)
    args = parser.parse_args()
    with open(args.config_file) as f:
        cfg = yaml.safe_load(f)
    with open(cfg['MANIFEST']) as f:
        samples = json.load(f)['samples']
    paths = [os.path.basename(x['path']) for x in samples]
    if len(paths) != len(set(paths)):
        raise ValueError('Manifest filenames are not unique')
    lookup = {path: i for i, path in enumerate(paths)}
    labels = np.asarray([int(x['id']) for x in samples]); views = np.asarray([x['view'] for x in samples])
    root = Path(os.path.expanduser(cfg['DATA_ROOT']))
    query_all, gallery_all = cargo_split(root / 'query'), cargo_split(root / 'gallery')
    query = [x for x in query_all if os.path.basename(x[0]) in lookup]
    gallery = [x for x in gallery_all if os.path.basename(x[0]) in lookup]
    if len(query) != len(query_all) or len(gallery) != len(gallery_all):
        raise ValueError('Manifest must cover all official query and gallery images')
    qidx = np.array([lookup[os.path.basename(x[0])] for x in query]); gidx = np.array([lookup[os.path.basename(x[0])] for x in gallery])
    gpid = np.array([x[1] for x in gallery]); gcam = np.array([x[2] for x in gallery])
    gview = np.array([x[3] for x in gallery]); gname = np.array([os.path.basename(x[0]) for x in gallery])
    features = {}
    for name, path in cfg['FEATURES'].items():
        with np.load(path) as data:
            if not np.array_equal(data['labels'], labels) or not np.array_equal(data['views'], views):
                raise ValueError('Feature rows differ from manifest: ' + name)
            # Extracted features are already L2 normalized by eval_fl.extract.
            # Renormalizing here can change nearly tied retrieval rankings.
            features[name] = data['features'].astype(np.float32)
    features['ensemble'] = normalize(np.concatenate([features['aerial'], features['ground']], axis=1))
    # Report the same four official view protocols directly from the cached
    # features, using the evaluator's duplicate-image and same-camera rules.
    from fastreid.federated.evaluation import retrieval_metrics
    all_query = cargo_split(root / 'query')
    all_gallery = cargo_split(root / 'gallery')
    query_idx = np.asarray([lookup[os.path.basename(x[0])] for x in all_query], dtype=np.int64)
    gallery_idx = np.asarray([lookup[os.path.basename(x[0])] for x in all_gallery], dtype=np.int64)
    view_pairs = [('Aerial', 'Aerial', 'AA'), ('Ground', 'Ground', 'GG'),
                  ('Aerial', 'Ground', 'AG'), ('Ground', 'Aerial', 'GA')]
    result = {'protocol': {'description': 'official query/gallery, all IDs; same-camera positives and duplicate filenames excluded',
                           'query_total': len(query_all), 'query_in_common_set': len(query),
                           'gallery_total': len(gallery_all), 'gallery_in_common_set': len(gallery)}, 'models': {}, 'top10_overlap': {}}
    rankings = {}
    for name, x in features.items():
        # Match eval_fl: CPU float32 torch.mv for each query, then 1 - similarity.
        # GPU matmul may use TF32 and perturb rankings of near-equal similarities.
        tensor = torch.from_numpy(x)
        gallery_vectors = tensor[gidx]
        rows = {'AA': [], 'GG': [], 'AG': [], 'GA': []}; ranks = {}
        for i, (path, pid, cam, view) in enumerate(query):
            scores = -(1 - torch.mv(gallery_vectors, tensor[qidx[i]])).numpy()
            for other in ('Aerial', 'Ground'):
                label = ('A' if view == 'Aerial' else 'G') + ('A' if other == 'Aerial' else 'G')
                valid = (gview == other) & (gname != os.path.basename(path)) & ~((gpid == pid) & (gcam == cam))
                stat = retrieval_diagnostics(scores, gpid == pid, valid)
                if stat is not None:
                    top10 = stat.pop('top10')
                    ranks[(i, label)] = set(top10)
                    stat['rank5'] = float(np.any((gpid[top10[:5]] == pid)))
                    stat['rank10'] = float(np.any((gpid[top10] == pid)))
                    rows[label].append(stat)
        stats = {}
        for label, records in rows.items():
            margins = np.array([r['margin'] for r in records])
            stats[label] = {'queries': len(records), 'mAP': float(np.mean([r['mAP'] for r in records])) if records else None,
                            'rank1': float(np.mean([r['rank1'] for r in records])) if records else None,
                            'rank5': float(np.mean([r['rank5'] for r in records])) if records else None,
                            'rank10': float(np.mean([r['rank10'] for r in records])) if records else None,
                            'nearest_margin_mean': float(margins.mean()) if len(margins) else None,
                            'nearest_margin_nonpositive_fraction': float(np.mean(margins <= 0)) if len(margins) else None}
        protocols = {}
        for qv, gv, label in view_pairs:
            qrows = np.asarray([i for i, item in enumerate(all_query) if item[3] == qv], dtype=np.int64)
            grows = np.asarray([i for i, item in enumerate(all_gallery) if item[3] == gv], dtype=np.int64)
            qf = torch.from_numpy(x[query_idx[qrows]])
            gf = torch.from_numpy(x[gallery_idx[grows]])
            distances = (1 - qf @ gf.T).numpy()
            protocols[label] = retrieval_metrics(distances, [all_query[i] for i in qrows],
                                                  [all_gallery[i] for i in grows], True)
        stats['official_protocols'] = protocols
        result['models'][name] = stats; rankings[name] = ranks
        print('Retrieval diagnostics:', name, flush=True)
    for other in ('aerial', 'ground', 'centralized', 'pretrained_vit', 'ensemble'):
        common = set(rankings['fedavg']) & set(rankings[other])
        result['top10_overlap']['fedavg__' + other] = {'mean_overlap_fraction': float(np.mean([len(rankings['fedavg'][q] & rankings[other][q]) / 10 for q in common])),
                                                         'queries': len(common)}
    output = Path(cfg['OUTPUT']) / 'retrieval_diagnostics_cpu.json'
    with output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print('Retrieval analysis complete:', output, flush=True)


if __name__ == '__main__':
    main()
