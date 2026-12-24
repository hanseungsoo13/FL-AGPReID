#!/usr/bin/env python3
"""View FedAvg with opposite-local minus own-local per-image features."""
import argparse
import copy
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import yaml



from fastreid.federated.feature_perturbation import make_cross_teachers



def main():
    import fastreid.federated.training as trainer
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args()
    s=yaml.safe_load(Path(args.config).read_text())
    if s.get('METHOD')!='fedavg' or s.get('CLIENT_SPLIT')!='view' or s.get('CAMERA_OBJECTIVE')!='baseline' or s.get('VIEW_SAM','none')!='none':
        raise ValueError('Expected baseline two-view FedAvg without SAM')
    trainer.train(s, perturbation='cross_model_feature')
if __name__=='__main__':main()
