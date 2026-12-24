#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import yaml
import fastreid.federated.training as trainer
p = argparse.ArgumentParser()
p.add_argument('--config', required=True)
s = yaml.safe_load(Path(p.parse_args().config).read_text())
assert s['ROUNDS'] == 60 and s['STOP_ROUND'] == 21 and s['EARLY_BLOCK'] == 6
trainer.train(s)
