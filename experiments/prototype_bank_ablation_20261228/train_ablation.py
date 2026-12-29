import os
EXPERIMENT = os.environ['BANK_EXPERIMENT']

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
from fastreid.federated.camera_objectives import moon_loss, prototype_loss, relaxed_contrastive_loss
from fastreid.federated.checkpoints import load_checkpoint
from fastreid.federated.runner import run_rounds, run_clients
from fastreid.federated.report import resnet_manifest
from fastreid.federated.output_paths import reserve_run_directory



def _validate_resume(checkpoint, cfg):
    required = {'random_state', 'numpy_state', 'torch_state', 'cuda_states', 'covariance'}
    if not required.issubset(checkpoint):
        raise ValueError('Checkpoint lacks RNG or covariance state required for exact resume')
    method = cfg.get('METHOD', 'fedavg')
    original = checkpoint['config']
    original_method = original.get('METHOD')
    if (original_method is not None and original_method != method) or (method == 'centralized' and original_method != 'centralized'):
        raise ValueError('Resume method differs from checkpoint')
    ignored = {'OUTPUT', 'RESUME_CHECKPOINT', 'BACKEND', 'METHOD', 'SAVE_EVERY'}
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
    if method == 'centralized' and checkpoint.get('round', 0) > 0 and 'optimizer_state' not in checkpoint:
        raise ValueError('Centralized resume requires optimizer state; legacy checkpoints are evaluation-only')
    if cfg.get('OBJECTIVE') == 'moon' and checkpoint.get('round', 0) > 0 and 'previous_models' not in checkpoint:
        raise ValueError('MOON resume requires previous client models')



def restore_resume(checkpoint, cfg, device):
    _validate_resume(checkpoint, cfg)
    random.setstate(checkpoint['random_state'])
    np.random.set_state(checkpoint['numpy_state'])
    torch.set_rng_state(checkpoint['torch_state'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state_all(checkpoint['cuda_states'])
    return checkpoint['model'], checkpoint['heads'], checkpoint['covariance'], checkpoint['round']


def train(cfg):
    cfg = dict(cfg)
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
    if cfg.get('METHOD', 'fedavg') == 'centralized':
        groups = {'central': [record for client in sorted(groups) for record in groups[client]]}
    out = reserve_run_directory(cfg['OUTPUT'])
    cfg['OUTPUT'] = str(out)
    print('Output directory: {}'.format(out), flush=True)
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
    centralized = cfg.get('METHOD', 'fedavg') == 'centralized'
    objective = cfg.get('OBJECTIVE', 'baseline')
    print('Method: {} (CE{}; {})'.format('MEDA' if meda else ('Centralized' if centralized else 'FedAvg'), ' + Triplet' if cfg.get('TRIPLET_WEIGHT', 0) > 0 else '', 'covariance weighting after warmup' if meda else ('single shared classifier' if centralized else 'data-size weighting')), flush=True)
    print('TRAINING_MANIFEST ' + json.dumps(resnet_manifest(cfg), sort_keys=True), flush=True)
    print('Clients:', {cam: (len(ds), len(ds.labels)) for cam, ds in datasets.items()},
          'query:', len(query), 'gallery:', len(gallery), flush=True)
    model = Encoder(str(Path(cfg['PRETRAIN']).expanduser())).to(device)
    global_state = copy.deepcopy(model.cpu().state_dict())
    heads = {cam: nn.Linear(512, len(ds.labels)).state_dict() for cam, ds in datasets.items()}
    covariance = None
    previous_models = {}
    optimizer_state = None
    start_round = 0
    if resume is not None:
        global_state, heads, covariance, start_round = restore_resume(resume, cfg, device)
        if not meda:
            covariance = None
        previous_models = resume.get('previous_models', {})
        optimizer_state = resume.get('optimizer_state') if centralized else None
        print('Resuming from round {}'.format(start_round), flush=True)
    def train_round(round_index):
        nonlocal global_state, covariance, optimizer_state
        states, sizes, losses, objective_losses, covariances, centered_batches = [], [], [], [], [], []
        def train_client(cam):
            nonlocal optimizer_state
            model.load_state_dict(global_state); model.to(device).train()
            global_teacher = previous_teacher = prototypes = None
            if objective == 'moon' and round_index > 0:
                global_teacher = copy.deepcopy(model).eval()
                previous_teacher = copy.deepcopy(model).eval()
                previous_teacher.load_state_dict(previous_models[cam])
                for teacher in (global_teacher, previous_teacher):
                    for parameter in teacher.parameters():
                        parameter.requires_grad_(False)
            if objective == 'prototype':
                model.eval()
                proto_records = groups[cam]
                if EXPERIMENT == 'sample3':
                    by_id = {}
                    for rec in proto_records:
                        by_id.setdefault(rec[1], []).append(rec)
                    rng = random.Random(4200000 + round_index * 1000 + int(cam))
                    proto_records = [r for pid in sorted(by_id) for r in rng.sample(by_id[pid], min(3, len(by_id[pid])))]
                proto_loader = DataLoader(Images(proto_records, False), batch_size=cfg['BATCH_SIZE'],
                                          shuffle=False, num_workers=cfg['WORKERS'])
                sums = torch.zeros((len(datasets[cam].labels), 512), device=device)
                counts = torch.zeros(len(datasets[cam].labels), device=device)
                with torch.no_grad():
                    for proto_images, proto_labels in proto_loader:
                        proto_labels = proto_labels.to(device)
                        values = model(proto_images.to(device)).float()
                        sums.index_add_(0, proto_labels, values)
                        counts.index_add_(0, proto_labels, torch.ones_like(proto_labels, dtype=torch.float))
                if (counts == 0).any():
                    raise ValueError('Missing local prototype')
                prototypes = sums / counts[:, None]
                model.train()
            captured, handles = {}, []
            if objective == 'fedrcl':
                for layer in cfg['RCL_LAYERS']:
                    stage = getattr(model.backbone, 'layer{}'.format(layer))
                    handles.append(stage.register_forward_hook(
                        lambda module, inputs, output, layer=layer: captured.__setitem__(layer, output.mean(dim=(2, 3)))))
            head = nn.Linear(512, len(datasets[cam].labels)).to(device)
            head.load_state_dict(heads[cam])
            optimizer = torch.optim.SGD(
                [{'params': model.backbone.parameters(), 'lr': cfg['LR'] * .1},
                 {'params': model.bottleneck.parameters()}, {'params': head.parameters()}],
                lr=cfg['LR'], momentum=.9, weight_decay=5e-4, nesterov=True)
            if centralized and optimizer_state is not None:
                optimizer.load_state_dict(optimizer_state)
            negative_rng = torch.Generator(device=device)
            negative_rng.manual_seed(8400000 + round_index * 1000 + int(cam))
            client_losses, client_objective_losses = [], []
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
                    extra = None
                    if objective == 'moon' and round_index > 0:
                        with torch.no_grad():
                            global_features = global_teacher(images)
                            previous_features = previous_teacher(images)
                        extra = moon_loss(features, global_features, previous_features, cfg['OBJECTIVE_TEMPERATURE'])
                    elif objective == 'prototype':
                        if EXPERIMENT == 'negative336':
                            import torch.nn.functional as F
                            logits = F.normalize(features.float(), dim=1) @ F.normalize(prototypes.float(), dim=1).t() / cfg['OBJECTIVE_TEMPERATURE']
                            k = min(336, logits.shape[1] - 1)
                            scores = torch.rand(logits.shape, device=device, generator=negative_rng)
                            scores.scatter_(1, labels[:, None], -1.)
                            neg = scores.topk(k, dim=1).indices
                            selected = torch.cat((logits.gather(1, labels[:, None]), logits.gather(1, neg)), dim=1)
                            extra = F.cross_entropy(selected, torch.zeros(len(labels), dtype=torch.long, device=device))
                        else:
                            extra = prototype_loss(features, labels, prototypes, cfg['OBJECTIVE_TEMPERATURE'])
                    elif objective == 'fedrcl':
                        extra = torch.stack([relaxed_contrastive_loss(captured[layer], labels, cfg['OBJECTIVE_TEMPERATURE'], cfg['RCL_THRESHOLD'], cfg['RCL_BETA']) for layer in cfg['RCL_LAYERS']]).mean()
                    if extra is not None:
                        loss = loss + cfg['OBJECTIVE_WEIGHT'] * extra
                        client_objective_losses.append(float(extra.detach()))
                    if not torch.isfinite(loss):
                        raise ValueError('Non-finite loss at round {}, camera {}'.format(round_index + 1, cam))
                    client_losses.append(float(loss.detach()))
                    loss.backward(); optimizer.step()
                    if cfg.get('MAX_BATCHES') and batch_index + 1 >= cfg['MAX_BATCHES']:
                        break
            for handle in handles:
                handle.remove()
            if centralized:
                optimizer_state = copy.deepcopy(optimizer.state_dict())
            heads[cam] = copy.deepcopy(head.cpu().state_dict())
            local_state = copy.deepcopy(model.cpu().state_dict())
            if objective == 'moon':
                previous_models[cam] = local_state
            states.append(local_state)
            if meda:
                if not torch.isfinite(last_cov).all():
                    raise ValueError('Non-finite covariance at round {}, camera {}'.format(round_index + 1, cam))
                covariances.append(last_cov); centered_batches.append(centered.cpu())
            sizes.append(len(datasets[cam])); losses.append(float(np.mean(client_losses)))
            objective_losses.append(float(np.mean(client_objective_losses)) if client_objective_losses else None)
        run_clients(sorted(loaders), train_client)
        weights = sizes if not meda or round_index < cfg['WARMUP_ROUNDS'] else [covariance_max_eigenvalue(batch) for batch in centered_batches]
        if sum(weights) <= 0:
            raise ValueError('Covariance aggregation weights are zero')
        if meda:
            covariance = sum(c * (w / sum(weights)) for c, w in zip(covariances, weights))
        global_state = weighted_state(states, weights)
        print('Round {}/{} loss={} objective={} extra_loss={} weights={}'.format(round_index + 1, cfg['ROUNDS'], losses, objective, objective_losses, weights), flush=True)
        if should_save_checkpoint(round_index + 1, cfg):
            path = out / ('round_{:04d}.pth'.format(round_index + 1))
            if path.exists():
                raise FileExistsError(str(path))
            checkpoint = {'round': round_index + 1, 'model': global_state, 'heads': heads,
                          'covariance': covariance, 'config': cfg}
            if centralized:
                checkpoint['optimizer_state'] = optimizer_state
            if objective == 'moon':
                checkpoint['previous_models'] = previous_models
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
