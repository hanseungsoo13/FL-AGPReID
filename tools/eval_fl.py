#!/usr/bin/env python3
import argparse
import json
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from fastreid.data.common import CommDataset
from fastreid.data.build import fast_batch_collator
from fastreid.data.transforms import build_transforms
from fastreid.federated.data import load_data
from fastreid.federated.evaluation import retrieval_metrics
from fastreid.federated.training import make_cfg
from fastreid.federated.output_paths import write_unique_json
from fastreid.modeling import build_model


def extract(model, cfg, items, batch_size):
    ds = CommDataset(items, build_transforms(cfg, is_train=False), relabel=False)
    loader = DataLoader(ds, batch_size=batch_size, num_workers=cfg.DATALOADER.NUM_WORKERS, collate_fn=fast_batch_collator)
    vectors = []
    with torch.no_grad():
        for batch in loader:
            images = batch['images'].to(model.device)
            images = (images - model.pixel_mean) / model.pixel_std
            a, b = model.backbone(images, batch['camids'].to(model.device))
            vectors.append(F.normalize((a-b).flatten(1), dim=1).cpu())
    return torch.cat(vectors) if vectors else torch.empty((0, 768))


def model_view_for_data(data_view, fixed_local_model):
    return fixed_local_model if fixed_local_model is not None else data_view


def main():
    p = argparse.ArgumentParser(description='Evaluate global or client-specific VDT backbones')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--models', choices=('global', 'local'), default='global')
    p.add_argument('--local-model', choices=('Aerial', 'Ground'), help='Use this client model for both views; requires --models local')
    p.add_argument('--split', choices=('test', 'validation'), default='validation')
    p.add_argument('--allow-same-camera', action='store_true', help='retain same-camera positives but still remove identical images')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    if args.local_model and args.models != 'local':
        p.error('--local-model requires --models local')
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    s = checkpoint['settings']
    train, query, gallery = load_data(s)
    if args.split == 'validation':
        if not checkpoint['val_ids']:
            raise ValueError('This run has no validation IDs; use --split test')
        validation = [x for x in train if x[1] in set(checkpoint['val_ids'])]
        grouped = {}
        for item in validation: grouped.setdefault((item[1], item[2]), []).append(item)
        query, gallery = [], []
        for samples in grouped.values():
            query.extend(samples[::2]); gallery.extend(samples[1::2])
    features, subsets = {}, {}
    for view in ('Aerial', 'Ground'):
        state = checkpoint['clients'][model_view_for_data(view, args.local_model)]
        cfg = make_cfg(s, state['heads.weight'].shape[0], False)
        model = build_model(cfg); model.load_state_dict(state)
        if args.models == 'global':
            if checkpoint['global_backbone'] is None: raise ValueError('Checkpoint has no global backbone')
            model.backbone.load_state_dict(checkpoint['global_backbone'])
        model.eval()
        for kind, items in [('q', query), ('g', gallery)]:
            chosen = [x for x in items if x[3] == view]
            subsets[(view, kind)] = chosen
            features[(view, kind)] = extract(model, cfg, chosen, args.batch_size)
        del model
    results = {}
    for a, b, label in [('Aerial', 'Aerial', 'AA'), ('Ground', 'Ground', 'GG'), ('Aerial', 'Ground', 'AG'), ('Ground', 'Aerial', 'GA')]:
        q, g = subsets[(a, 'q')], subsets[(b, 'g')]
        # One query at a time avoids materializing the full distance matrix.
        rows = []
        for i, vector in enumerate(features[(a, 'q')]):
            distance = (1 - torch.mv(features[(b, 'g')], vector)).numpy()[None, :]
            rows.append(retrieval_metrics(distance, q[i:i+1], g, not args.allow_same_camera))
        valid = sum(x['valid_queries'] for x in rows)
        out = {'valid_queries': valid, 'invalid_queries': len(q) - valid}
        for metric in ('rank1', 'rank5', 'rank10', 'mAP', 'mINP'):
            out[metric] = sum(x[metric] for x in rows if x['valid_queries']) / valid if valid else None
        results[label] = out
    result = {'split': args.split, 'models': args.models, 'exclude_same_camera': not args.allow_same_camera, 'protocols': results}
    if args.local_model:
        result['local_model'] = args.local_model
    output = write_unique_json(args.output, result, allow_nan=True)
    print('Saved {}'.format(output), flush=True)
    print(json.dumps(result, indent=2))

if __name__ == '__main__': main()
