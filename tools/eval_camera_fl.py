#!/usr/bin/env python3
"""Evaluate a camera-client ViT global backbone on the official dataset split."""
import argparse
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from fastreid.data.common import CommDataset
from fastreid.data.build import fast_batch_collator
from fastreid.data.transforms import build_transforms
from fastreid.federated.checkpoints import load_checkpoint
from fastreid.federated.data import load_data, camera_label
from fastreid.federated.evaluation import retrieval_metrics
from fastreid.federated.training import make_cfg
from fastreid.federated.output_paths import write_unique_json
from fastreid.modeling import build_model


def extract(model, cfg, items, batch_size, image_format=None):
    data = CommDataset(items, build_transforms(cfg, is_train=False), relabel=False, image_format=image_format)
    loader = DataLoader(data, batch_size=batch_size, num_workers=cfg.DATALOADER.NUM_WORKERS, collate_fn=fast_batch_collator)
    features = []
    with torch.no_grad():
        for batch in loader:
            images = batch['images'].to(model.device)
            images = (images - model.pixel_mean) / model.pixel_std
            vectors = model.backbone(images).flatten(1)
            features.append(F.normalize(vectors, dim=1).cpu())
    return torch.cat(features) if features else torch.empty((0, cfg.MODEL.BACKBONE.FEAT_DIM))


def metrics(query, gallery, qvec, gvec):
    rows = []
    for i, vector in enumerate(qvec):
        distance = (1 - torch.mv(gvec, vector)).numpy()[None, :]
        rows.append(retrieval_metrics(distance, query[i:i+1], gallery))
    valid = sum(row['valid_queries'] for row in rows)
    out = {'valid_queries': valid, 'invalid_queries': len(query) - valid}
    for key in ('rank1', 'rank5', 'rank10', 'mAP', 'mINP'):
        out[key] = sum(row[key] for row in rows if row['valid_queries']) / valid if valid else None
    return out



AGREID_PROTOCOLS = {
    'exp1': 'exp1_aerial_to_cctv.txt',
    'exp2': 'exp2_aerial_to_wearable.txt',
    'exp4': 'exp4_cctv_to_aerial.txt',
    'exp5': 'exp5_wearable_to_aerial.txt',
}


def select_agreid_protocol(root, listing, query, gallery):
    """Select exact query/gallery entries in the order specified by the list."""
    root = Path(root).expanduser().resolve()
    indices = {}
    for kind, items in (('query', query), ('gallery', gallery)):
        indices[kind] = {Path(item[0]).resolve().relative_to(root).as_posix(): i
                         for i, item in enumerate(items)}
    chosen = {'query': [], 'gallery': []}
    seen = set()
    for line in Path(listing).read_text().splitlines():
        name = line.strip()
        if not name:
            continue
        kind = name.split('/', 1)[0]
        if kind not in indices or name not in indices[kind]:
            raise ValueError('Protocol entry not present in query/gallery: {}'.format(name))
        if name in seen:
            raise ValueError('Duplicate protocol entry: {}'.format(name))
        seen.add(name)
        chosen[kind].append(indices[kind][name])
    if not chosen['query'] or not chosen['gallery']:
        raise ValueError('Protocol must include both query and gallery entries')
    return chosen['query'], chosen['gallery']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--protocol', choices=sorted(AGREID_PROTOCOLS),
                        help='Evaluate one AG-ReID v2 protocol list; otherwise evaluate all images')
    args = parser.parse_args()
    _, checkpoint = load_checkpoint(args.checkpoint, expected='fastreid')
    settings = checkpoint['settings']
    if settings.get('CLIENT_SPLIT', 'view') not in ('camera', 'view') or checkpoint['global_backbone'] is None:
        raise ValueError('Expected a camera-client FedAvg global checkpoint')
    _, query, gallery = load_data(settings)
    if args.protocol:
        if settings['DATASET'] != 'agreidv2':
            raise ValueError('--protocol is available only for AG-ReID v2')
        data_root = Path(settings['DATA_ROOT']).expanduser()
        listing = data_root.parent / AGREID_PROTOCOLS[args.protocol]
        qi, gi = select_agreid_protocol(data_root, listing, query, gallery)
        query, gallery = [query[i] for i in qi], [gallery[i] for i in gi]
    client = next(iter(checkpoint['clients'].values()))
    cfg = make_cfg(settings, client['heads.weight'].shape[0], False)
    model = build_model(cfg)
    model.backbone.load_state_dict(checkpoint['global_backbone'])
    model.eval()
    image_format = 'RGB' if settings['DATASET'] == 'cp2108' else None
    qvec, gvec = extract(model, cfg, query, args.batch_size, image_format), extract(model, cfg, gallery, args.batch_size, image_format)
    if args.protocol:
        result = {'split': 'test', 'dataset': 'agreidv2', 'protocol': args.protocol,
                  'protocol_file': str(listing), 'models': 'global',
                  'exclude_same_camera': True, 'query_count': len(query),
                  'gallery_count': len(gallery), 'metrics': metrics(query, gallery, qvec, gvec)}
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('x') as f:
            json.dump(result, f, indent=2, allow_nan=False)
        print(json.dumps(result, indent=2))
        return
    result = {'split': 'official_test', 'models': 'global', 'exclude_same_camera': True,
              'overall': metrics(query, gallery, qvec, gvec), 'camera_pairs': {}}
    result['view_protocols'] = {}
    for qview, gview, label in [('Aerial', 'Aerial', 'AA'), ('Ground', 'Ground', 'GG'),
                                ('Aerial', 'Ground', 'AG'), ('Ground', 'Aerial', 'GA')]:
        qi = [i for i, x in enumerate(query) if x[3] == qview]
        gi = [i for i, x in enumerate(gallery) if x[3] == gview]
        result['view_protocols'][label] = metrics(
            [query[i] for i in qi], [gallery[i] for i in gi], qvec[qi], gvec[gi])
    for qc in sorted({x[2] for x in query}):
        qi = [i for i, x in enumerate(query) if x[2] == qc]
        for gc in sorted({x[2] for x in gallery}):
            if qc == gc:
                continue
            gi = [i for i, x in enumerate(gallery) if x[2] == gc]
            result['camera_pairs']['{}-{}'.format(camera_label(qc, settings['DATASET']), camera_label(gc, settings['DATASET']))] = metrics(
                [query[i] for i in qi], [gallery[i] for i in gi], qvec[qi], gvec[gi])
    output = write_unique_json(args.output, result)
    print('Saved {}'.format(output), flush=True)
    print(json.dumps(result['overall'], indent=2))


if __name__ == '__main__':
    main()
