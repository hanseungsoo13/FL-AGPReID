#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import yaml
from experiments.early_consistency_20261222.train_early_consistency import adapt_source, replace_once, early_patch_tokens, patch_consistency_loss
import fastreid.federated.training as trainer
p = argparse.ArgumentParser()
p.add_argument('--config', required=True)
s = yaml.safe_load(Path(p.parse_args().config).read_text())
assert s['ROUNDS'] == 60 and s['STOP_ROUND'] == 21 and s['EARLY_BLOCK'] == 6
trainer.early_patch_tokens = early_patch_tokens
trainer.patch_consistency_loss = patch_consistency_loss
source = adapt_source(Path(trainer.__file__).read_text())
source = replace_once(source, "for round_no in range(start_round, s['ROUNDS']):", "for round_no in range(start_round, min(s['ROUNDS'], s['STOP_ROUND'])):")
exec(compile(source, trainer.__file__, 'exec'), trainer.__dict__)
trainer.train(s)
