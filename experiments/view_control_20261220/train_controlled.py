#!/usr/bin/env python3
"""Run existing trainers for 20 rounds without changing their LR horizon."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import yaml
from mixed_split import mixed_clients

def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError('Expected exactly one occurrence: ' + old)
    return source.replace(old, new, 1)

def run(config_path, kind):
    with open(config_path) as f: settings = yaml.safe_load(f)
    assert settings['ROUNDS'] == 60 and settings['STOP_ROUND'] == 20
    if kind == 'mixed':
        import fastreid.federated.training as mod
        source = Path(mod.__file__).read_text()
        source = replace_once(source, "clients = {v: [x for x in data if x[3] == v] for v in ('Aerial', 'Ground')}", "clients, audit = mixed_clients(data, s['SEED']); print('MIXED_AUDIT='+json.dumps(audit, sort_keys=True), flush=True); Path(s['AUDIT_PATH']).write_text(json.dumps(audit, indent=2))")
        mod.__dict__['mixed_clients'] = mixed_clients
    else:
        import tools.train_centralized as mod
        source = Path(mod.__file__).read_text()
        source = replace_once(source, 'dataset = CommDataset(data, build_transforms(cfg, is_train=True), relabel=True)', "dataset = CommDataset(data, build_transforms(cfg, is_train=True), relabel=True, image_format='RGB' if s['DATASET'] == 'cp2108' else None)")
    source = replace_once(source, "for round_no in range(start_round, s['ROUNDS']):", "for round_no in range(start_round, min(s['ROUNDS'], s['STOP_ROUND'])):")
    exec(compile(source, mod.__file__, 'exec'), mod.__dict__)
    mod.train(settings)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--config', required=True); p.add_argument('--kind', required=True, choices=['mixed', 'central'])
    a = p.parse_args(); run(a.config, a.kind)
