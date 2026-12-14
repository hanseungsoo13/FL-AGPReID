#!/usr/bin/env python3
import argparse
import math
import os
import random
import sys
from pathlib import Path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import torch
import yaml
from fastreid.data.common import CommDataset
from fastreid.data.build import build_reid_train_loader
from fastreid.data.transforms import build_transforms
from fastreid.federated.data import load_data
from fastreid.federated.ditto import backbone_penalty, reference_parameters, log_penalty
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from fastreid.solver import build_optimizer
from fastreid.utils.events import EventStorage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config-file', required=True)
    args = parser.parse_args()
    with open(args.config_file) as f: p = yaml.safe_load(f)
    source = torch.load(p['SOURCE'], map_location='cpu')
    s = source['settings']
    lam = float(p.get('LAMBDA', 0.0))
    if lam < 0: raise ValueError('LAMBDA must be nonnegative')
    if lam and source['global_backbone'] is None: raise ValueError('Ditto FT requires a global backbone')
    output = Path(p['OUTPUT'])
    if output.exists(): raise FileExistsError('Choose a new OUTPUT directory: {}'.format(output))
    random.seed(s['SEED']); np.random.seed(s['SEED']); torch.manual_seed(s['SEED'])
    train, _, _ = load_data(s)
    ids = set(source['train_ids'])
    output.mkdir(parents=True)
    for view in ('Aerial', 'Ground'):
        items = [x for x in train if x[1] in ids and x[3] == view]
        state = source['clients'][view]
        cfg = make_cfg(s, state['heads.weight'].shape[0], False)
        cfg.SOLVER.BASE_LR = p['LR']
        dataset = CommDataset(items, build_transforms(cfg, is_train=True), relabel=True)
        if dataset.num_classes != state['heads.weight'].shape[0]: raise ValueError('Training identity count differs from checkpoint')
        loader = iter(build_reid_train_loader(cfg, train_set=dataset))
        model = build_model(cfg); model.load_state_dict(state)
        if source['global_backbone'] is not None: model.backbone.load_state_dict(source['global_backbone'])
        reference = reference_parameters(model.backbone) if lam else None
        model.train()
        optimizer, _ = build_optimizer(cfg, model, contiguous=False)
        scaler = torch.cuda.amp.GradScaler(enabled=s['AMP'] and s['DEVICE'].startswith('cuda'))
        total = p['EPOCHS'] * (len(items) // s['BATCH_SIZE'])
        if total <= 0: raise ValueError('No personalization updates')
        warmup = max(1, int(total * p['WARMUP_FRACTION']))
        with EventStorage() as storage:
            for step in range(total):
                factor = (0.01 + 0.99 * step / warmup) if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
                for group in optimizer.param_groups: group['lr'] = p['LR'] * factor
                batch = next(loader)
                for key in ('images', 'targets', 'camids'): batch[key] = batch[key].to(s['DEVICE'])
                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=scaler.is_enabled()): reid_loss = sum(model(batch).values())
                penalty = backbone_penalty(model.backbone, reference) if lam else None
                loss = reid_loss + lam * penalty if lam else reid_loss
                if lam and (step == 0 or step == total - 1 or (step + 1) % max(1, total // p['EPOCHS']) == 0):
                    log_penalty(model, reid_loss, penalty, lam, '{} step={}/{}'.format(view, step + 1, total))
                if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); storage.step()
        source['clients'][view] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print('{} loss={:.4f} updates={}'.format(view, loss.item(), total), flush=True)
        del model, optimizer
    source['personalization'] = p
    torch.save(source, str(output / 'checkpoint.pth'))

if __name__ == '__main__': main()
