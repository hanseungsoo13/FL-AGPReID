#!/usr/bin/env python3
"""Extend saved feature arrays with only previously excluded test images."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import yaml
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.eval_fl import extract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-file', required=True)
    args = parser.parse_args()
    with open(args.config_file) as f:
        config = yaml.safe_load(f)
    output = Path(config['OUTPUT'])
    if output.exists():
        raise FileExistsError(output)
    with open(config['MANIFEST']) as f:
        manifest = json.load(f)
    records = manifest['samples']; base_count = manifest['base_images']
    labels = np.asarray([x['id'] for x in records]); views = np.asarray([x['view'] for x in records])
    with np.load(config['BASE_FEATURES']) as base:
        if len(base['features']) != base_count or not np.array_equal(base['labels'], labels[:base_count]) or not np.array_equal(base['views'], views[:base_count]):
            raise ValueError('Base features do not match manifest')
        vectors = base['features']
    checkpoint = torch.load(config['CHECKPOINT'], map_location='cpu')
    state = checkpoint['clients'][config['CLIENT']]
    settings = checkpoint['settings'].copy(); settings['DEVICE'] = config['DEVICE']
    cfg = make_cfg(settings, state['heads.weight'].shape[0], False)
    model = build_model(cfg); model.load_state_dict(state)
    if config.get('GLOBAL_BACKBONE', False):
        model.backbone.load_state_dict(checkpoint['global_backbone'])
    model.eval()
    missing = [(x['path'], x['id'], x['camera'], x['view']) for x in records[base_count:]]
    print('Extracting additional images:', len(missing), flush=True)
    appended = extract(model, cfg, missing, config['BATCH_SIZE']).numpy()
    all_vectors = np.concatenate([vectors, appended], axis=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(output), features=all_vectors, labels=labels, views=views)
    print('Saved', output, all_vectors.shape, flush=True)


if __name__ == '__main__':
    main()
