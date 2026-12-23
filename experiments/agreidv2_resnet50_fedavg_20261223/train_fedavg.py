"""Plain camera-based FedAvg for AG-ReID.v2 with the MEDA experiment setup."""
import argparse
import copy
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from fastreid.federated.resnet50_fedavg import Encoder, Images, load_splits, should_save_checkpoint, weighted_state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    seed = cfg['SEED']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device = torch.device(cfg['DEVICE'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    groups, query, gallery = load_splits(cfg['DATA_ROOT'], cfg.get('DATASET', 'agreidv2'))
    out = Path(cfg['OUTPUT']).expanduser()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.yml').write_text(yaml.safe_dump(cfg))
    datasets = {cam: Images(records, True) for cam, records in groups.items()}
    loaders = {cam: DataLoader(ds, batch_size=cfg['BATCH_SIZE'], shuffle=True,
                               num_workers=cfg['WORKERS'], drop_last=True) for cam, ds in datasets.items()}
    if any(len(loader) == 0 for loader in loaders.values()):
        raise ValueError('Each client must have at least one full batch')
    print('Method: plain FedAvg (CE only; data-size weighted aggregation every round)', flush=True)
    print('Clients:', {cam: (len(ds), len(ds.labels)) for cam, ds in datasets.items()},
          'query:', len(query), 'gallery:', len(gallery), flush=True)
    model = Encoder(str(Path(cfg['PRETRAIN']).expanduser())).to(device)
    global_state = copy.deepcopy(model.cpu().state_dict())
    heads = {cam: nn.Linear(512, len(ds.labels)).state_dict() for cam, ds in datasets.items()}
    for round_index in range(cfg['ROUNDS']):
        states, sizes, losses = [], [], []
        for cam in sorted(loaders):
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
                    loss = nn.functional.cross_entropy(head(model(images)), labels)
                    if not torch.isfinite(loss):
                        raise ValueError('Non-finite loss at round {}, camera {}'.format(round_index + 1, cam))
                    client_losses.append(float(loss.detach()))
                    loss.backward(); optimizer.step()
                    if cfg.get('MAX_BATCHES') and batch_index + 1 >= cfg['MAX_BATCHES']:
                        break
            heads[cam] = copy.deepcopy(head.cpu().state_dict())
            states.append(copy.deepcopy(model.cpu().state_dict()))
            sizes.append(len(datasets[cam])); losses.append(float(np.mean(client_losses)))
        global_state = weighted_state(states, sizes)
        print('Round {}/{} loss={} weights={}'.format(round_index + 1, cfg['ROUNDS'], losses, sizes), flush=True)
        if should_save_checkpoint(round_index + 1, cfg):
            path = out / ('round_{:04d}.pth'.format(round_index + 1))
            torch.save({'round': round_index + 1, 'model': global_state, 'heads': heads,
                        'covariance': None, 'config': cfg}, path)


if __name__ == '__main__':
    main()
