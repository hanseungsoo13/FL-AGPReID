#!/usr/bin/env python3
"""Centralized VDT baseline using the same components and losses as FL."""
import argparse
import json
import math
import os
import random
import shutil
from collections import Counter
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import torch
import yaml
from fastreid.data.common import CommDataset
from fastreid.data.build import build_reid_train_loader
from fastreid.data.datasets.agreidv2 import split_train_ids
from fastreid.data.transforms import build_transforms
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.federated.output_paths import reserve_run_directory
from fastreid.modeling import build_model
from fastreid.solver import build_optimizer
from fastreid.utils.events import EventStorage


def training_steps(data, settings):
    batch = settings['BATCH_SIZE']
    if settings.get('MATCH_CAMERA_UPDATES', False):
        counts = Counter(item[2] for item in data)
        return sum(count // batch for count in counts.values())
    sizes = {v: sum(x[3] == v for x in data) for v in ('Aerial', 'Ground')}
    steps = len(data) // batch
    if steps != sum(n // batch for n in sizes.values()):
        raise ValueError('Centralized and combined FL update counts differ; choose an explicit matching budget')
    return steps


def train(s):
    s = dict(s)
    random.seed(s['SEED']); np.random.seed(s['SEED']); torch.manual_seed(s['SEED'])
    if not Path(s['PRETRAIN']).is_file():
        raise FileNotFoundError('Pretrained weights missing: {}'.format(s['PRETRAIN']))
    data, _, _ = load_data(s)
    data, val = split_train_ids(data, s['VAL_FRACTION'], s['SEED'], s.get('TOY_IDS'))
    sizes = {v: sum(x[3] == v for x in data) for v in ('Aerial', 'Ground')}
    batch, instances = s['BATCH_SIZE'], s['INSTANCES']
    if batch % instances or batch < 2 * instances or len({x[1] for x in data}) < batch // instances:
        raise ValueError('Invalid batch size, instances, or number of training IDs')
    steps = training_steps(data, s)
    cfg = make_cfg(s, len({x[1] for x in data}), True)
    if not cfg.MODEL.BACKBONE.INNER_SUB or cfg.MODEL.LOSSES.CE.VIEW_ID or cfg.MODEL.LOSSES.CE.VIEW_OREG:
        raise ValueError('Expected VDT view token enabled and view losses disabled')
    dataset = CommDataset(data, build_transforms(cfg, is_train=True), relabel=True, image_format='RGB' if s['DATASET'] == 'cp2108' else None)
    loader = build_reid_train_loader(cfg, train_set=dataset)
    model = build_model(cfg)
    start_round = 0
    if s.get('RESUME_CHECKPOINT'):
        checkpoint = torch.load(s['RESUME_CHECKPOINT'], map_location='cpu')
        model.load_state_dict(checkpoint['clients']['Aerial'])
        start_round = checkpoint['round']
        print('Resuming from epoch {}'.format(start_round), flush=True)
    model.train()
    output = reserve_run_directory(s['OUTPUT'])
    s['OUTPUT'] = str(output)
    print('Output directory: {}'.format(output), flush=True)
    total = s['ROUNDS'] * s['LOCAL_EPOCHS'] * steps
    warmup = max(1, int(total * s['WARMUP_FRACTION']))
    print('Centralized training: samples={} IDs={} client_sizes={} updates_per_round={} total_updates={}'.format(len(data), len({x[1] for x in data}), sizes, steps * s['LOCAL_EPOCHS'], total), flush=True)
    print('View ID and orthogonality losses disabled.', flush=True)
    iteration = iter(loader)
    for round_no in range(start_round, s['ROUNDS']):
        if round_no >= s.get('STOP_ROUND', s['ROUNDS']):
            break
        optimizer, _ = build_optimizer(cfg, model, contiguous=False)
        scaler = torch.cuda.amp.GradScaler(enabled=s['AMP'] and s['DEVICE'].startswith('cuda'))
        with EventStorage() as storage:
            for j in range(s['LOCAL_EPOCHS'] * steps):
                step = round_no * s['LOCAL_EPOCHS'] * steps + j
                factor = (0.01 + 0.99 * step / warmup) if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
                for group in optimizer.param_groups: group['lr'] = s['LR'] * factor
                batch_data = next(iteration)
                for key in ('images', 'targets', 'camids'): batch_data[key] = batch_data[key].to(s['DEVICE'])
                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                    losses = model(batch_data)
                    loss = sum(losses.values())
                if step == 0: print('Loss terms: {}'.format(sorted(losses)), flush=True)
                if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); storage.step()
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        backbone = {k: v.detach().cpu().clone() for k, v in model.backbone.state_dict().items()}
        # Both evaluation views use the same centralized model and shared classifier.
        checkpoint = {'settings': s, 'round': round_no + 1, 'global_backbone': backbone,
                      'clients': {'Aerial': state, 'Ground': state}, 'sizes': sizes,
                      'train_ids': sorted({x[1] for x in data}), 'val_ids': sorted({x[1] for x in val})}
        torch.save(checkpoint, str(output / 'checkpoint.pth'))
        if s.get('SAVE_ROUND_CHECKPOINTS', False) and (round_no + 1) % s.get('ROUND_CHECKPOINT_PERIOD', 1) == 0:
            shutil.copyfile(str(output / 'checkpoint.pth'), str(output / ('round_%02d.pth' % (round_no + 1))))
        with (output / 'round_metrics.jsonl').open('a') as f:
            f.write(json.dumps({'round': round_no + 1, 'loss': loss.item(), 'updates': steps * s['LOCAL_EPOCHS']}) + '\n')
        print('round={} loss={:.4f} updates={}'.format(round_no + 1, loss.item(), steps * s['LOCAL_EPOCHS']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-file', required=True)
    args = parser.parse_args()
    with open(args.config_file) as f: settings = yaml.safe_load(f)
    train(settings)
