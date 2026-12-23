"""ResNet-50 experiment components, compatible with existing checkpoints."""
from pathlib import Path
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision import models, transforms

from fastreid.federated.data import load_data


def load_splits(root, dataset='agreidv2', client_grouping='camera'):
    if client_grouping not in ('camera', 'view'):
        raise ValueError('Unsupported client grouping: {}'.format(client_grouping))
    if client_grouping == 'view' and dataset != 'agreidv2':
        raise ValueError('View grouping is supported only for AGReIDv2')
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


def weighted_state(states, weights):
    total = sum(weights)
    if total <= 0:
        raise ValueError('Aggregation weights must sum to a positive value')
    result = {}
    for key in states[0]:
        values = [s[key] for s in states]
        if values[0].is_floating_point():
            result[key] = sum(v * (w / total) for v, w in zip(values, weights))
        else:
            result[key] = values[0].clone()
    return result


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
