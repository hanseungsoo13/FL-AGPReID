#!/usr/bin/env python3
"""Run existing trainers for 20 rounds without changing their LR horizon."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import yaml

def run(config_path, kind):
    with open(config_path) as f: settings = yaml.safe_load(f)
    assert settings['ROUNDS'] == 60 and settings['STOP_ROUND'] == 20
    if kind == 'mixed':
        from fastreid.federated.training import train
        train(settings, client_partition='mixed_view')
        return
    from tools.train_centralized import train
    train(settings)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--config', required=True); p.add_argument('--kind', required=True, choices=['mixed', 'central'])
    a = p.parse_args(); run(a.config, a.kind)
