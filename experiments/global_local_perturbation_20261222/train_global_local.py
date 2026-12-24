#!/usr/bin/env python3
"""FedAvg using previous-local to current-global prototype shifts."""
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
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
from fastreid.federated.direction_perturbation import global_local_directions_for_round as directions_for_round, prototype_perturbed_triplet as perturbed_triplet






def main():
    import fastreid.federated.training as trainer
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args();s=yaml.safe_load(Path(args.config).read_text())
    if s.get('METHOD')!='fedavg' or s.get('CLIENT_SPLIT')!='view' or s.get('CAMERA_OBJECTIVE')!='baseline':raise ValueError('Expected two-view baseline FedAvg')
    trainer.train(s, perturbation='global_local_prototype')
if __name__=='__main__':main()
