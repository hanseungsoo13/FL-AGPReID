#!/usr/bin/env python3
"""FedAvg with one direction from separately computed view prototype means."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import torch
from torch.utils.data import DataLoader
from fastreid.data.common import CommDataset
from fastreid.data.build import fast_batch_collator
from fastreid.data.transforms import build_transforms
from fastreid.modeling import build_model
from fastreid.federated.training import make_cfg
from fastreid.federated.rng import preserve_rng
from fastreid.federated.direction_perturbation import mean_prototype, mean_directions
import argparse
import yaml
import fastreid.federated.training as trainer





if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    settings = yaml.safe_load(Path(parser.parse_args().config).read_text())
    if settings.get('CLIENT_SPLIT') != 'view' or settings.get('METHOD') != 'fedavg' or settings.get('CAMERA_OBJECTIVE') != 'baseline':
        raise ValueError('Expected baseline view-separated FedAvg')
    trainer.train(settings, perturbation='mean_view')
