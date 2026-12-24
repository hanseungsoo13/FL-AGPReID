#!/usr/bin/env python3
"""Apply existing ViT objectives to view clients, preserving the training horizon."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]



def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); args=p.parse_args()
    sys.path.insert(0, str(ROOT))
    import yaml
    import fastreid.federated.training as trainer
    with open(args.config) as f: settings=yaml.safe_load(f)
    if settings['CLIENT_SPLIT'] != 'view' or not 1 <= settings['STOP_ROUND'] <= settings['ROUNDS']:
        raise ValueError('Expected view clients and a valid stop round')
    trainer.train(settings)

if __name__=='__main__': main()
