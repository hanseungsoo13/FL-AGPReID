#!/usr/bin/env python3
"""Evaluate either legacy federated checkpoint format using one YAML entry point."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from fastreid.federated.checkpoints import load_checkpoint
from tools.eval_camera_fl_fast import evaluate as evaluate_fastreid
from tools.eval_resnet50_fedavg import evaluate as evaluate_resnet


def evaluate(settings):
    if not isinstance(settings, dict):
        raise ValueError('Expected an evaluation settings mapping')
    unknown = set(settings) - {'CHECKPOINT', 'OUTPUT', 'DEVICE', 'BATCH_SIZE', 'WORKERS'}
    if unknown:
        raise ValueError('Unsupported evaluation settings: {}'.format(sorted(unknown)))
    if not settings.get('CHECKPOINT') or not settings.get('OUTPUT'):
        raise ValueError('CHECKPOINT and OUTPUT are required')
    cfg = dict(settings)
    cfg.setdefault('BATCH_SIZE', 64)
    cfg.setdefault('WORKERS', 4)
    if not isinstance(cfg['BATCH_SIZE'], int) or cfg['BATCH_SIZE'] < 1 or not isinstance(cfg['WORKERS'], int) or cfg['WORKERS'] < 0:
        raise ValueError('Invalid BATCH_SIZE or WORKERS')
    kind, checkpoint = load_checkpoint(Path(cfg['CHECKPOINT']).expanduser())
    if kind == 'fastreid':
        return evaluate_fastreid(cfg['CHECKPOINT'], cfg['OUTPUT'], batch_size=cfg['BATCH_SIZE'], device=cfg.get('DEVICE'), workers=cfg['WORKERS'], checkpoint=checkpoint)
    cfg.setdefault('DEVICE', 'cuda:0')
    return evaluate_resnet(cfg, checkpoint=checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-file', required=True)
    args = parser.parse_args()
    with open(args.config_file) as f:
        settings = yaml.safe_load(f)
    evaluate(settings)


if __name__ == '__main__':
    main()
