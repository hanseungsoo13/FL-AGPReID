#!/usr/bin/env python3
"""Apply existing ViT objectives to view clients, preserving the training horizon."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('Unexpected training source: ' + old)
    return source.replace(old, new, 1)

def adapt_source(source):
    source = replace_once(source, "s.get('CLIENT_SPLIT') != 'camera'", "s.get('CLIENT_SPLIT') not in ('camera', 'view')")
    return replace_once(source, "for round_no in range(start_round, s['ROUNDS']):", "for round_no in range(start_round, min(s['ROUNDS'], s['STOP_ROUND'])):")

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); args=p.parse_args()
    sys.path.insert(0, str(ROOT))
    import yaml
    import fastreid.federated.training as trainer
    with open(args.config) as f: settings=yaml.safe_load(f)
    if settings['CLIENT_SPLIT'] != 'view' or not 1 <= settings['STOP_ROUND'] <= settings['ROUNDS']:
        raise ValueError('Expected view clients and a valid stop round')
    source=adapt_source(Path(trainer.__file__).read_text())
    exec(compile(source, trainer.__file__, 'exec'), trainer.__dict__)
    trainer.train(settings)

if __name__=='__main__': main()
