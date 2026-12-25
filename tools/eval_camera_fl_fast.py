#!/usr/bin/env python3
"""Batched camera evaluation with the same exclusions as eval_camera_fl.py."""
import argparse
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
from fastreid.federated.checkpoints import load_checkpoint
from fastreid.federated.output_paths import write_unique_json
from fastreid.federated.data import load_data
from fastreid.federated.evaluation import compute
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.eval_camera_fl import extract



def evaluate(checkpoint_path, output_path, batch_size=64, device=None, workers=None, checkpoint=None):
    if checkpoint is None:
        _, checkpoint = load_checkpoint(checkpoint_path, expected='fastreid')
    s = dict(checkpoint['settings'])
    if device is not None: s['DEVICE'] = device
    if workers is not None: s['WORKERS'] = workers
    if checkpoint['global_backbone'] is None: raise ValueError('Expected global backbone')
    _, query, gallery = load_data(s)
    client = next(iter(checkpoint['clients'].values())); cfg = make_cfg(s, client['heads.weight'].shape[0], False)
    model = build_model(cfg); model.backbone.load_state_dict(checkpoint['global_backbone']); model.eval()
    image_format = 'RGB' if s['DATASET'] == 'cp2108' else None
    print('Extracting {} queries and {} gallery images'.format(len(query), len(gallery)), flush=True)
    qvec = extract(model, cfg, query, batch_size, image_format).numpy()
    gvec = extract(model, cfg, gallery, batch_size, image_format).numpy()
    print('Computing retrieval metrics', flush=True)
    result = compute(query, gallery, qvec, gvec, s['DATASET'])
    output = write_unique_json(output_path, result)
    print('Saved {}'.format(output), flush=True)
    print(json.dumps(result['overall'], indent=2), flush=True)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.output, args.batch_size)

if __name__ == '__main__': main()
