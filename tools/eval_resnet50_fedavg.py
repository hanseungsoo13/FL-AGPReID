"""Evaluate ResNet-50 experiment checkpoints with the camera protocol."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from fastreid.federated.resnet50_fedavg import Encoder, Images, load_splits
from fastreid.federated.checkpoints import load_checkpoint
from fastreid.federated.data import camera_view
from fastreid.federated.evaluation import compute


def with_views(records, dataset='agreidv2'):
    if dataset not in ('agreidv2', 'cargo', 'cp2108'):
        raise ValueError('Unsupported dataset: {}'.format(dataset))
    return [(path, pid, cam, camera_view(cam, dataset)) for path, pid, cam in records]


def extract(model, records, device, batch_size, workers):
    loader = DataLoader(Images(records, False), batch_size=batch_size,
                        num_workers=workers, shuffle=False, pin_memory=True)
    vectors = []
    with torch.no_grad():
        for i, (images, _) in enumerate(loader):
            features = F.normalize(model(images.to(device, non_blocking=True)), p=2, dim=1)
            if not torch.isfinite(features).all():
                raise ValueError('Non-finite embedding at batch {}'.format(i))
            vectors.append(features.cpu())
            if (i + 1) % 100 == 0:
                print('features {}/{}'.format(min((i + 1) * batch_size, len(records)), len(records)), flush=True)
    return torch.cat(vectors).numpy()


def evaluate(cfg, checkpoint=None):
    output = Path(cfg['OUTPUT']).expanduser()
    if output.exists():
        raise FileExistsError(str(output))
    if checkpoint is None:
        _, checkpoint = load_checkpoint(Path(cfg['CHECKPOINT']).expanduser(), expected='resnet')
    root = Path(checkpoint['config']['DATA_ROOT']).expanduser()
    dataset = checkpoint['config'].get('DATASET', 'agreidv2')
    _, query, gallery = load_splits(root, dataset)
    device = torch.device(cfg['DEVICE'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    model = Encoder(str(Path(checkpoint['config']['PRETRAIN']).expanduser()))
    model.load_state_dict(checkpoint['model'], strict=True)
    model.to(device).eval()
    print('Checkpoint round {}; query {}; gallery {}'.format(checkpoint['round'], len(query), len(gallery)), flush=True)
    qvec = extract(model, query, device, cfg['BATCH_SIZE'], cfg['WORKERS'])
    print('Extracting gallery', flush=True)
    gvec = extract(model, gallery, device, cfg['BATCH_SIZE'], cfg['WORKERS'])
    print('Computing retrieval metrics', flush=True)
    result = compute(with_views(query, dataset), with_views(gallery, dataset), qvec, gvec, dataset)
    result.update({'dataset': dataset, 'checkpoint': cfg['CHECKPOINT'], 'round': checkpoint['round'],
                   'feature': 'normalized ResNet-50 512-dimensional encoder', 'test_time_flip': False})
    with output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result['overall'], indent=2), flush=True)
    print('Saved {}'.format(output), flush=True)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    evaluate(cfg)

if __name__ == '__main__':
    main()
