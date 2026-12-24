#!/usr/bin/env python3
"""Cross-model image perturbations matched to per-image Global-Local norms."""
import argparse
import copy
import functools
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
import yaml
from fastreid.federated.rng import preserve_rng
from fastreid.federated.feature_perturbation import make_cross_teachers, perturbed_triplet







from fastreid.federated.feature_perturbation import make_matched_teachers, match_norm, matched_feature_shift

def main():
    import fastreid.federated.training as trainer
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args()
    s=yaml.safe_load(Path(args.config).read_text());eps=float(s.get('NORM_EPS',1e-12))
    if s.get('METHOD')!='fedavg' or s.get('CLIENT_SPLIT')!='view' or s.get('CAMERA_OBJECTIVE')!='baseline' or s.get('VIEW_SAM','none')!='none':
        raise ValueError('Expected baseline two-view FedAvg without SAM')
    if eps <= 0:raise ValueError('NORM_EPS must be positive')
    trainer.train(s, perturbation='cross_model_norm_matched')
if __name__=='__main__':main()
