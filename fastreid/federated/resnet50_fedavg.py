"""ResNet-50 experiment components, compatible with existing checkpoints."""
from pathlib import Path
import math
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision import models, transforms

from fastreid.federated.data import load_data
from fastreid.federated.aggregation import weighted_average_first_buffer as weighted_state


# Reject settings that this legacy-compatible ResNet profile cannot honor.
def validate_legacy_settings(settings):
    supported = {
        'DATASET', 'DATA_ROOT', 'PRETRAIN', 'OUTPUT', 'DEVICE', 'SEED',
        'ROUNDS', 'LOCAL_EPOCHS', 'BATCH_SIZE', 'WORKERS', 'LR',
        'SAVE_EVERY', 'SAVE_AFTER', 'MAX_BATCHES', 'CLIENT_GROUPING',
        'TRIPLET_WEIGHT', 'TRIPLET_MARGIN', 'NUM_INSTANCES', 'METHOD', 'BACKEND',
        'AGGREGATION_WEIGHTING', 'VIEW_SAM', 'WARMUP_ROUNDS', 'AUGMENTATION_SCALE', 'RESUME_CHECKPOINT',
        'OBJECTIVE', 'OBJECTIVE_WEIGHT', 'OBJECTIVE_TEMPERATURE', 'RCL_LAYERS', 'RCL_THRESHOLD', 'RCL_BETA',
    }
    unknown = set(settings) - supported
    if unknown:
        raise ValueError('Unsupported ResNet FedAvg settings: {}'.format(sorted(unknown)))
    method = settings.get('METHOD', 'fedavg')
    if method not in ('fedavg', 'meda', 'centralized'):
        raise ValueError('Unsupported METHOD: {}'.format(method))
    if method == 'meda':
        warmup = settings.get('WARMUP_ROUNDS')
        if not isinstance(warmup, int) or warmup < 1 or warmup > settings.get('ROUNDS', 0) or settings.get('BATCH_SIZE', 0) < 2:
            raise ValueError('MEDA requires valid WARMUP_ROUNDS and a batch size of at least 2')
        if 'AGGREGATION_WEIGHTING' in settings:
            raise ValueError('MEDA uses covariance weighting after warmup')
    elif 'WARMUP_ROUNDS' in settings or 'AUGMENTATION_SCALE' in settings:
        raise ValueError('MEDA settings require METHOD: meda')
    objective = settings.get('OBJECTIVE', 'baseline')
    if objective not in ('baseline', 'moon', 'prototype', 'shared_prototype', 'fedrcl'):
        raise ValueError('Unsupported OBJECTIVE')
    if objective != 'baseline':
        if method != 'fedavg':
            raise ValueError('Federated objectives require METHOD: fedavg')
        weight, temperature = settings.get('OBJECTIVE_WEIGHT'), settings.get('OBJECTIVE_TEMPERATURE')
        if not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0 or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('Objective requires nonnegative weight and positive temperature')
    elif any(k in settings for k in ('OBJECTIVE_WEIGHT', 'OBJECTIVE_TEMPERATURE')):
        raise ValueError('Objective parameters require a federated objective')
    rcl_keys = ('RCL_LAYERS', 'RCL_THRESHOLD', 'RCL_BETA')
    if objective == 'fedrcl':
        layers = settings.get('RCL_LAYERS')
        if not isinstance(layers, list) or not layers or len(set(layers)) != len(layers) or any(not isinstance(x, int) or x not in (1, 2, 3, 4) for x in layers):
            raise ValueError('RCL_LAYERS must contain distinct ResNet stages 1–4')
        if any(not isinstance(settings.get(k), (int, float)) or not math.isfinite(settings[k]) for k in ('RCL_THRESHOLD', 'RCL_BETA')):
            raise ValueError('FedRCL requires finite threshold and beta')
        if settings.get('TRIPLET_WEIGHT', 0) <= 0:
            raise ValueError('FedRCL requires identity sampling and triplet loss')
    elif any(k in settings for k in rcl_keys):
        raise ValueError('RCL settings require OBJECTIVE: fedrcl')
    for key, expected in (('BACKEND', 'torchvision_resnet50'), ('AGGREGATION_WEIGHTING', 'samples'),
                          ('VIEW_SAM', 'none')):
        if settings.get(key, expected) != expected:
            raise ValueError('{} is unsupported by the ResNet training profile'.format(key))
    if settings.get('CLIENT_GROUPING', 'camera') not in ('camera', 'view'):
        raise ValueError('CLIENT_GROUPING must be camera or view')
    for key, minimum in (('ROUNDS', 1), ('LOCAL_EPOCHS', 1), ('BATCH_SIZE', 1),
                         ('SAVE_EVERY', 1), ('SAVE_AFTER', 0), ('WORKERS', 0)):
        if key in settings and (not isinstance(settings[key], int) or settings[key] < minimum):
            raise ValueError('{} must be an integer >= {}'.format(key, minimum))
    weight = settings.get('TRIPLET_WEIGHT', 0)
    if not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
        raise ValueError('TRIPLET_WEIGHT must be nonnegative')
    if weight > 0:
        margin, instances, batch = settings.get('TRIPLET_MARGIN'), settings.get('NUM_INSTANCES'), settings.get('BATCH_SIZE')
        if not isinstance(margin, (int, float)) or not math.isfinite(margin) or margin < 0 or not isinstance(instances, int) or not isinstance(batch, int) or instances < 2 or batch % instances or batch // instances < 2:
            raise ValueError('TRIPLET_WEIGHT requires a valid TRIPLET_MARGIN and NUM_INSTANCES')
    elif 'NUM_INSTANCES' in settings or 'TRIPLET_MARGIN' in settings:
        raise ValueError('Triplet settings require positive TRIPLET_WEIGHT')


def load_splits(root, dataset='agreidv2', client_grouping='camera'):
    if client_grouping not in ('camera', 'view'):
        raise ValueError('Unsupported client grouping: {}'.format(client_grouping))
    train, query, gallery = load_data({'DATA_ROOT': str(root), 'DATASET': dataset})
    groups = {}
    for path, pid, camera, view in train:
        client = camera if client_grouping == 'camera' else ('A' if view == 'Aerial' else 'G')
        groups.setdefault(client, []).append((path, pid, camera))
    return groups, [x[:3] for x in query], [x[:3] for x in gallery]


def should_save_checkpoint(round_number, cfg):
    after = cfg.get('SAVE_AFTER', 0)
    every = cfg['SAVE_EVERY']
    if every <= 0 or after < 0:
        raise ValueError('SAVE_EVERY must be positive and SAVE_AFTER non-negative')
    return round_number > after and (round_number % every == 0 or round_number == cfg['ROUNDS'])



class Images(Dataset):
    def __init__(self, records, training):
        self.records = records
        self.labels = {pid: i for i, pid in enumerate(sorted({x[1] for x in records}))}
        ops = [transforms.Resize((256, 128))]
        if training:
            ops += [transforms.Pad(10), transforms.RandomCrop((256, 128)), transforms.RandomHorizontalFlip()]
        ops += [transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
        self.transform = transforms.Compose(ops)
    def __len__(self): return len(self.records)
    def __getitem__(self, index):
        path, pid, cam = self.records[index]
        with Image.open(path) as image:
            return self.transform(image.convert('RGB')), self.labels[pid]


class Encoder(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        self.backbone = models.resnet50(pretrained=False)
        self.backbone.load_state_dict(torch.load(pretrained, map_location='cpu'))
        self.backbone.fc = nn.Identity()
        self.bottleneck = nn.Sequential(nn.Linear(2048,512), nn.BatchNorm1d(512), nn.Dropout(.5))
    def forward(self, x): return self.bottleneck(self.backbone(x))
