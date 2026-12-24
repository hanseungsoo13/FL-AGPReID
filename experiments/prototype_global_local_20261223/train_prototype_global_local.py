#!/usr/bin/env python3
"""Existing local prototype contrast combined with global-local feature triplet."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import yaml




def main():
    import fastreid.federated.training as trainer
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args()
    s=yaml.safe_load(Path(args.config).read_text())
    if s['METHOD']!='fedavg' or s['CLIENT_SPLIT']!='view' or s['CAMERA_OBJECTIVE']!='prototype' or s.get('VIEW_SAM','none')!='none':
        raise ValueError('Expected two-view FedAvg with prototype objective and no SAM')
    if not 1<=s['STOP_ROUND']<=s['ROUNDS']:raise ValueError('Invalid STOP_ROUND')
    trainer.train(s, perturbation='prototype_global_local')
if __name__=='__main__':main()
