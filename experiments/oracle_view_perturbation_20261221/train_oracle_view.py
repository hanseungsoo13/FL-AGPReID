#!/usr/bin/env python3
"""Two-view FedAvg with round-fixed cross-view prototype perturbations."""
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from fastreid.data.common import CommDataset
from fastreid.data.build import fast_batch_collator
from fastreid.data.transforms import build_transforms
from fastreid.modeling import build_model
from fastreid.federated.training import make_cfg
from fastreid.federated.rng import preserve_rng
from experiments.view_methods_20261220.view_trainer import adapt_source, replace_once


def directions_for_round(settings, data, clients, cfg, global_backbone):
    # Evaluate every training image exactly once using a frozen global backbone.
    with preserve_rng():
        model = build_model(make_cfg(settings, len({x[1] for x in clients['Aerial']}), False))
        model.backbone.load_state_dict(global_backbone)
        model.eval()
        ds = CommDataset(data, build_transforms(cfg, is_train=False), relabel=True)
        loader = DataLoader(ds, batch_size=settings['BATCH_SIZE'], num_workers=settings['WORKERS'], collate_fn=fast_batch_collator)
        sums = torch.zeros((2, ds.num_classes, cfg.MODEL.BACKBONE.FEAT_DIM), device=model.device)
        counts = torch.zeros((2, ds.num_classes), device=model.device)
        with torch.no_grad():
            for batch in loader:
                images = batch['images'].to(model.device)
                images = (images - model.pixel_mean) / model.pixel_std
                features = model.backbone(images).flatten(1).float()
                labels = batch['targets'].to(model.device)
                for view_index, view in enumerate(('Aerial', 'Ground')):
                    mask = torch.tensor([v == view for v in batch['viewids']], device=model.device)
                    sums[view_index].index_add_(0, labels[mask], features[mask])
                    counts[view_index].index_add_(0, labels[mask], torch.ones_like(labels[mask], dtype=torch.float))
        both = (counts[0] > 0) & (counts[1] > 0)
        delta = sums[1] / counts[1].clamp(min=1)[:, None] - sums[0] / counts[0].clamp(min=1)[:, None]
        result = {}
        for name in ('Aerial', 'Ground'):
            local_ids = sorted({item[1] for item in clients[name]})
            indices = torch.tensor([ds.pid_dict[pid] for pid in local_ids], device=model.device)
            result[name] = (delta[indices].detach(), both[indices].detach())
            print('prototype client={} shared_ids={}/{} images={}'.format(name, int(both[indices].sum()), len(local_ids), len(clients[name])), flush=True)
        return result


def perturb_triplet(features, labels, delta, available, view, alpha):
    # Features are pre-neck backbone outputs; sampled original features remain differentiable.
    features = features.flatten(1).float()
    valid = available[labels]
    if not valid.any():
        return features.sum() * 0
    sign = 1.0 if view == 'Aerial' else -1.0
    anchor = features[valid] + sign * float(alpha) * delta[labels[valid]]
    dist = torch.cdist(anchor, features, p=2)
    same = labels[valid, None].eq(labels[None, :])
    if not (~same).any(1).all():
        raise ValueError('Perturbed triplet requires at least two identities')
    positive = dist.masked_fill(~same, float('-inf')).max(1).values
    negative = dist.masked_fill(same, float('inf')).min(1).values
    return F.softplus(positive - negative).mean()


def main():
    import fastreid.federated.training as trainer
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); args=p.parse_args()
    s=yaml.safe_load(Path(args.config).read_text())
    if s['CLIENT_SPLIT'] != 'view' or s['METHOD'] != 'fedavg' or s.get('CAMERA_OBJECTIVE') != 'baseline':
        raise ValueError('Expected baseline view-separated FedAvg')
    source=adapt_source(Path(trainer.__file__).read_text())
    source=replace_once(source, "        round_start_global = global_backbone\n", "        round_start_global = global_backbone\n        print('Generating prototypes round={}'.format(round_no + 1), flush=True)\n        oracle_directions = directions_for_round(s, data, clients, cfgs['Aerial'], global_backbone)\n")
    source=replace_once(source, "            captured = {}\n            handles = []\n", "            captured = {}\n            handles = []\n            handles.append(model.backbone.register_forward_hook(lambda module, inputs, output: captured.__setitem__('oracle_feature', output)))\n")
    source=replace_once(source, "                        extra = None\n                        if objective == 'moon'", "                        extra = perturb_triplet(captured['oracle_feature'], batch_data['targets'], oracle_directions[name][0], oracle_directions[name][1], name, s['VIEW_ALPHA'])\n                        loss = loss + s['VIEW_LAMBDA'] * extra\n                        if objective == 'moon'")
    source=replace_once(source, "                        if extra is not None: loss = loss + s['OBJECTIVE_WEIGHT'] * extra", "                        if extra is not None and objective != 'baseline': loss = loss + s['OBJECTIVE_WEIGHT'] * extra")
    trainer.directions_for_round=directions_for_round; trainer.perturb_triplet=perturb_triplet
    exec(compile(source,trainer.__file__,'exec'),trainer.__dict__)
    trainer.train(s)

if __name__=='__main__': main()
