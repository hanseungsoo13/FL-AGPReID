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
from fastreid.federated.direction_perturbation import oracle_directions_for_round as directions_for_round, oracle_perturb_triplet as perturb_triplet






def main(perturbation='oracle_view'):
    import fastreid.federated.training as trainer
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); args=p.parse_args()
    s=yaml.safe_load(Path(args.config).read_text())
    if s['CLIENT_SPLIT'] != 'view' or s['METHOD'] != 'fedavg' or s.get('CAMERA_OBJECTIVE') != 'baseline':
        raise ValueError('Expected baseline view-separated FedAvg')
    trainer.train(s, perturbation=perturbation)

if __name__=='__main__': main()
