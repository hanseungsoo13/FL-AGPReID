#!/usr/bin/env python3
"""Centralized shared-backbone VDT with single-view batches."""
import argparse
import json
import math
import os
import random
import shutil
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
from fastreid.modeling.heads.build import build_heads
from fastreid.solver import build_optimizer
from fastreid.utils.events import EventStorage


def train(s):
    s = dict(s)
    random.seed(s['SEED']); np.random.seed(s['SEED']); torch.manual_seed(s['SEED'])
    if not Path(s['PRETRAIN']).is_file(): raise FileNotFoundError(s['PRETRAIN'])
    data, _, _ = load_data(s)
    data, val = split_train_ids(data, s['VAL_FRACTION'], s['SEED'], s.get('TOY_IDS'))
    clients = {v: [x for x in data if x[3] == v] for v in ('Aerial', 'Ground')}
    sizes = {v: len(x) for v, x in clients.items()}
    separate = s['SEPARATE_HEADS']
    ids = {v: len({x[1] for x in items}) for v, items in clients.items()}
    all_ids = sorted({x[1] for x in data})
    all_cameras = sorted({x[2] for x in data})
    cfg = make_cfg(s, ids['Aerial'] if separate else len(all_ids), True)
    if not cfg.MODEL.BACKBONE.INNER_SUB or cfg.MODEL.LOSSES.CE.VIEW_ID or cfg.MODEL.LOSSES.CE.VIEW_OREG:
        raise ValueError('Expected view token enabled and view losses disabled')
    loaders = {}
    for view, items in clients.items():
        ds = CommDataset(items, build_transforms(cfg, is_train=True), relabel=True)
        if not separate:
            ds.pid_dict = {pid: i for i, pid in enumerate(all_ids)}
        ds.cam_dict = {cam: i for i, cam in enumerate(all_cameras)}
        loaders[view] = build_reid_train_loader(cfg, train_set=ds)
    model = build_model(cfg)
    if separate:
        ground_cfg = make_cfg(s, ids['Ground'], False)
        model.aerial_head = model.heads
        model.ground_head = build_heads(ground_cfg).to(s['DEVICE'])
    start_epoch = 0
    if s.get('RESUME_CHECKPOINT'):
        checkpoint = torch.load(s['RESUME_CHECKPOINT'], map_location='cpu')
        state = checkpoint['clients']['Aerial']
        model.load_state_dict(state, strict=False)
        if separate:
            ground = checkpoint['clients']['Ground']
            model.ground_head.load_state_dict({k[len('heads.'):]: v for k, v in ground.items() if k.startswith('heads.')})
        start_epoch = checkpoint['round']
        print('Resuming from epoch {}'.format(start_epoch), flush=True)
    model.train()
    steps = {v: len(items) // s['BATCH_SIZE'] for v, items in clients.items()}
    epoch_steps = sum(steps.values()) * s['LOCAL_EPOCHS']
    total = s['ROUNDS'] * epoch_steps
    warmup = max(1, int(total * s['WARMUP_FRACTION']))
    output = reserve_run_directory(s['OUTPUT'])
    s['OUTPUT'] = str(output)
    print('Output directory: {}'.format(output), flush=True)
    print('single-view batches; separate heads={}; sizes={}; classes={}; steps per epoch={}; total={}'.format(separate, sizes, ids if separate else len(all_ids), steps, total), flush=True)
    iters = {v: iter(loader) for v, loader in loaders.items()}
    for epoch in range(start_epoch, s['ROUNDS']):
        if separate: model.heads = model.aerial_head
        optimizer, _ = build_optimizer(cfg, model, contiguous=False)
        scaler = torch.cuda.amp.GradScaler(enabled=s['AMP'] and s['DEVICE'].startswith('cuda'))
        schedule = [v for v in ('Aerial', 'Ground') for _ in range(steps[v] * s['LOCAL_EPOCHS'])]
        random.shuffle(schedule)
        with EventStorage() as storage:
            for j, view in enumerate(schedule):
                if separate: model.heads = model.aerial_head if view == 'Aerial' else model.ground_head
                step = epoch * epoch_steps + j
                factor = (0.01 + 0.99 * step / warmup) if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
                for group in optimizer.param_groups: group['lr'] = s['LR'] * factor
                batch = next(iters[view])
                if set(batch['viewids']) != {view}: raise RuntimeError('Mixed-view batch')
                for key in ('images', 'targets', 'camids'): batch[key] = batch[key].to(s['DEVICE'])
                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                    losses = model(batch); loss = sum(losses.values())
                if step == 0: print('loss terms:', sorted(losses), flush=True)
                if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); storage.step()
        states = {}
        for view in ('Aerial', 'Ground'):
            if separate: model.heads = model.aerial_head if view == 'Aerial' else model.ground_head
            states[view] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith(('aerial_head.', 'ground_head.'))}
        backbone = {k: v.detach().cpu().clone() for k, v in model.backbone.state_dict().items()}
        ckpt = {'settings': s, 'round': epoch + 1, 'global_backbone': backbone, 'clients': states, 'sizes': sizes,
                'train_ids': all_ids, 'val_ids': sorted({x[1] for x in val})}
        torch.save(ckpt, str(output / 'checkpoint.pth'))
        period = s.get('CHECKPOINT_PERIOD', 0)
        if period and (epoch + 1) % period == 0:
            shutil.copyfile(str(output / 'checkpoint.pth'), str(output / ('epoch_%02d.pth' % (epoch + 1))))
        with (output / 'round_metrics.jsonl').open('a') as f: f.write(json.dumps({'epoch': epoch + 1, 'loss': loss.item(), 'steps': steps}) + '\n')
        print('epoch={} loss={:.4f} updates={}'.format(epoch + 1, loss.item(), epoch_steps), flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--config-file', required=True)
    with open(p.parse_args().config_file) as f: train(yaml.safe_load(f))
