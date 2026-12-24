"""Legacy-compatible ResNet federated training with explicit FedAvg or MEDA."""
import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

from fastreid.federated.resnet50_fedavg import Encoder, Images, load_splits, should_save_checkpoint, weighted_state, validate_legacy_settings
from fastreid.federated.resnet_triplet import IdentityBatchSampler, batch_hard_triplet
from fastreid.federated.meda import augmented_logits, covariance_max_eigenvalue
from fastreid.federated.checkpoints import load_checkpoint
from fastreid.federated.runner import run_rounds, run_clients
from fastreid.federated.report import resnet_manifest



def _validate_resume(checkpoint, cfg):
    required = {'random_state', 'numpy_state', 'torch_state', 'cuda_states', 'covariance'}
    if not required.issubset(checkpoint):
        raise ValueError('Checkpoint lacks RNG or covariance state required for exact resume')
    method = cfg.get('METHOD', 'fedavg')
    original = checkpoint['config']
    original_method = original.get('METHOD')
    if original_method is not None and original_method != method:
        raise ValueError('Resume method differs from checkpoint')
    ignored = {'OUTPUT', 'RESUME_CHECKPOINT', 'BACKEND', 'METHOD'}
    previous = {k: v for k, v in original.items() if k not in ignored}
    current = {k: v for k, v in cfg.items() if k not in ignored}
    # Older MEDA-hosted FedAvg ran its entire schedule in warmup. Only that
    # historical configuration is equivalent to the standalone FedAvg path.
    if method == 'fedavg' and 'WARMUP_ROUNDS' in previous:
        if previous['WARMUP_ROUNDS'] < previous['ROUNDS']:
            raise ValueError('Cannot resume a MEDA schedule as FedAvg')
        previous.pop('WARMUP_ROUNDS')
        previous.pop('AUGMENTATION_SCALE', None)
    if previous != current:
        raise ValueError('Resume configuration differs from checkpoint')



def restore_resume(checkpoint, cfg, device):
    _validate_resume(checkpoint, cfg)
    random.setstate(checkpoint['random_state'])
    np.random.set_state(checkpoint['numpy_state'])
    torch.set_rng_state(checkpoint['torch_state'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state_all(checkpoint['cuda_states'])
    return checkpoint['model'], checkpoint['heads'], checkpoint['covariance'], checkpoint['round']


def train(cfg):
    validate_legacy_settings(cfg)
    seed = cfg['SEED']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device = torch.device(cfg['DEVICE'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    resume_path = cfg.get('RESUME_CHECKPOINT')
    resume = None
    if resume_path:
        _, resume = load_checkpoint(Path(resume_path).expanduser(), expected='resnet')
        _validate_resume(resume, cfg)
    groups, query, gallery = load_splits(cfg['DATA_ROOT'], cfg.get('DATASET', 'agreidv2'), cfg.get('CLIENT_GROUPING', 'camera'))
    out = Path(cfg['OUTPUT']).expanduser()
    out.mkdir(parents=True, exist_ok=bool(resume))
    if not (out / 'config.yml').exists():
        (out / 'config.yml').write_text(yaml.safe_dump(cfg))
    datasets = {cam: Images(records, True) for cam, records in groups.items()}
    if cfg.get('TRIPLET_WEIGHT', 0) > 0:
        loaders = {cam: DataLoader(ds, batch_sampler=IdentityBatchSampler(ds, cfg['BATCH_SIZE'], cfg['NUM_INSTANCES']), num_workers=cfg['WORKERS']) for cam, ds in datasets.items()}
    else:
        loaders = {cam: DataLoader(ds, batch_size=cfg['BATCH_SIZE'], shuffle=True,
                                   num_workers=cfg['WORKERS'], drop_last=True) for cam, ds in datasets.items()}
    if any(len(loader) == 0 for loader in loaders.values()):
        raise ValueError('Each client must have at least one full batch')
    meda = cfg.get('METHOD', 'fedavg') == 'meda'
    print('Method: {} (CE{}; {})'.format('MEDA' if meda else 'FedAvg', ' + Triplet' if cfg.get('TRIPLET_WEIGHT', 0) > 0 else '', 'covariance weighting after warmup' if meda else 'data-size weighting'), flush=True)
    print('TRAINING_MANIFEST ' + json.dumps(resnet_manifest(cfg), sort_keys=True), flush=True)
    print('Clients:', {cam: (len(ds), len(ds.labels)) for cam, ds in datasets.items()},
          'query:', len(query), 'gallery:', len(gallery), flush=True)
    model = Encoder(str(Path(cfg['PRETRAIN']).expanduser())).to(device)
    global_state = copy.deepcopy(model.cpu().state_dict())
    heads = {cam: nn.Linear(512, len(ds.labels)).state_dict() for cam, ds in datasets.items()}
    covariance = None
    start_round = 0
    if resume is not None:
        global_state, heads, covariance, start_round = restore_resume(resume, cfg, device)
        if not meda:
            covariance = None
        print('Resuming from round {}'.format(start_round), flush=True)
    def train_round(round_index):
        nonlocal global_state, covariance
        states, sizes, losses, covariances, centered_batches = [], [], [], [], []
        def train_client(cam):
            model.load_state_dict(global_state); model.to(device).train()
            head = nn.Linear(512, len(datasets[cam].labels)).to(device)
            head.load_state_dict(heads[cam])
            optimizer = torch.optim.SGD(
                [{'params': model.backbone.parameters(), 'lr': cfg['LR'] * .1},
                 {'params': model.bottleneck.parameters()}, {'params': head.parameters()}],
                lr=cfg['LR'], momentum=.9, weight_decay=5e-4, nesterov=True)
            client_losses = []
            for epoch in range(cfg['LOCAL_EPOCHS']):
                for batch_index, (images, labels) in enumerate(loaders[cam]):
                    images, labels = images.to(device), labels.to(device)
                    optimizer.zero_grad()
                    features = model(images)
                    logits = head(features)
                    if meda:
                        detached = features.detach()
                        centered = detached - detached.mean(dim=0)
                        last_cov = (centered.T @ centered / (len(detached) - 1)).cpu()
                        if round_index >= cfg['WARMUP_ROUNDS']:
                            logits = augmented_logits(logits, head.weight, labels, covariance.to(device), cfg.get('AUGMENTATION_SCALE', 1.0))
                    loss = nn.functional.cross_entropy(logits, labels)
                    if cfg.get('TRIPLET_WEIGHT', 0) > 0:
                        loss = loss + cfg['TRIPLET_WEIGHT'] * batch_hard_triplet(features, labels, cfg['TRIPLET_MARGIN'])
                    if not torch.isfinite(loss):
                        raise ValueError('Non-finite loss at round {}, camera {}'.format(round_index + 1, cam))
                    client_losses.append(float(loss.detach()))
                    loss.backward(); optimizer.step()
                    if cfg.get('MAX_BATCHES') and batch_index + 1 >= cfg['MAX_BATCHES']:
                        break
            heads[cam] = copy.deepcopy(head.cpu().state_dict())
            states.append(copy.deepcopy(model.cpu().state_dict()))
            if meda:
                if not torch.isfinite(last_cov).all():
                    raise ValueError('Non-finite covariance at round {}, camera {}'.format(round_index + 1, cam))
                covariances.append(last_cov); centered_batches.append(centered.cpu())
            sizes.append(len(datasets[cam])); losses.append(float(np.mean(client_losses)))
        run_clients(sorted(loaders), train_client)
        weights = sizes if not meda or round_index < cfg['WARMUP_ROUNDS'] else [covariance_max_eigenvalue(batch) for batch in centered_batches]
        if sum(weights) <= 0:
            raise ValueError('Covariance aggregation weights are zero')
        if meda:
            covariance = sum(c * (w / sum(weights)) for c, w in zip(covariances, weights))
        global_state = weighted_state(states, weights)
        print('Round {}/{} loss={} weights={}'.format(round_index + 1, cfg['ROUNDS'], losses, weights), flush=True)
        if should_save_checkpoint(round_index + 1, cfg):
            path = out / ('round_{:04d}.pth'.format(round_index + 1))
            if path.exists():
                raise FileExistsError(str(path))
            checkpoint = {'round': round_index + 1, 'model': global_state, 'heads': heads,
                          'covariance': covariance, 'config': cfg}
            checkpoint.update({'random_state': random.getstate(), 'numpy_state': np.random.get_state(),
                               'torch_state': torch.get_rng_state(),
                               'cuda_states': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []})
            torch.save(checkpoint, path)

    run_rounds(start_round, cfg['ROUNDS'], train_round)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    train(cfg)
