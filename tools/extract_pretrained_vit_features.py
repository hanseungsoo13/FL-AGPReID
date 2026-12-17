#!/usr/bin/env python3
"""Extract ImageNet-pretrained ViT CLS features for the official test manifest."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from fastreid.data.common import CommDataset
from fastreid.data.build import fast_batch_collator
from fastreid.data.transforms import build_transforms
from fastreid.federated.training import make_cfg
from fastreid.modeling.backbones.vision_transformer import build_vit_backbone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-file', required=True)
    args = parser.parse_args()
    with open(args.config_file) as f:
        config = yaml.safe_load(f)
    with open(config['TRAIN_CONFIG']) as f:
        settings = yaml.safe_load(f)
    settings['DEVICE'] = config['DEVICE']; settings['PRETRAIN'] = config['PRETRAIN']
    cfg = make_cfg(settings, 1, True)
    with open(config['MANIFEST']) as f:
        records = json.load(f)['samples']
    items = [(x['path'], x['id'], x['camera'], x['view']) for x in records]
    output = Path(config['OUTPUT'])
    if output.exists():
        raise FileExistsError(output)
    model = build_vit_backbone(cfg).to(config['DEVICE']).eval()
    dataset = CommDataset(items, build_transforms(cfg, is_train=False), relabel=False)
    loader = DataLoader(dataset, batch_size=config['BATCH_SIZE'], num_workers=cfg.DATALOADER.NUM_WORKERS, collate_fn=fast_batch_collator)
    mean = torch.tensor(cfg.MODEL.PIXEL_MEAN, device=config['DEVICE']).view(1, -1, 1, 1)
    std = torch.tensor(cfg.MODEL.PIXEL_STD, device=config['DEVICE']).view(1, -1, 1, 1)
    vectors = []
    with torch.no_grad():
        for batch in loader:
            images = (batch['images'].to(config['DEVICE']) - mean) / std
            feature = model(images, batch['camids'].to(config['DEVICE'])).flatten(1)
            vectors.append(F.normalize(feature, dim=1).cpu())
    x = torch.cat(vectors).numpy()
    np.savez_compressed(str(output), features=x, labels=np.asarray([x[1] for x in items]), views=np.asarray([x[3] for x in items]))
    print('Saved pretrained ViT CLS:', output, x.shape, flush=True)


if __name__ == '__main__':
    main()
