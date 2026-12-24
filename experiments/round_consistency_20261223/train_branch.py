#!/usr/bin/env python3
"""Train a single paired branch while keeping the 60-round schedule."""
import argparse, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import yaml
import fastreid.federated.training as trainer
p=argparse.ArgumentParser();p.add_argument('--config',required=True);s=yaml.safe_load(Path(p.parse_args().config).read_text())
if s['ROUNDS']!=60 or s['STOP_ROUND'] not in (1,21,41):raise ValueError('Invalid 60-round branch')
if bool(s.get('RESUME_CHECKPOINT')) != (s['STOP_ROUND']!=1):raise ValueError('Invalid starting checkpoint')
trainer.train(s, save_start_round0=True)
