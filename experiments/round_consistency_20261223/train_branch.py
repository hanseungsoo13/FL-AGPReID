#!/usr/bin/env python3
"""Train a single paired branch while keeping the 60-round schedule."""
import argparse, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import yaml
from experiments.early_consistency_20261222.train_early_consistency import adapt_source as adapt_early, replace_once, early_patch_tokens, patch_consistency_loss
from experiments.view_methods_20261220.view_trainer import adapt_source as adapt_base
import fastreid.federated.training as trainer
p=argparse.ArgumentParser();p.add_argument('--config',required=True);s=yaml.safe_load(Path(p.parse_args().config).read_text())
if s['ROUNDS']!=60 or s['STOP_ROUND'] not in (1,21,41):raise ValueError('Invalid 60-round branch')
if bool(s.get('RESUME_CHECKPOINT')) != (s['STOP_ROUND']!=1):raise ValueError('Invalid starting checkpoint')
source=Path(trainer.__file__).read_text()
if s['EARLY_WEIGHT']:
    trainer.early_patch_tokens=early_patch_tokens;trainer.patch_consistency_loss=patch_consistency_loss
    source=adapt_early(source)
    source=replace_once(source,"for round_no in range(start_round, s['ROUNDS']):","for round_no in range(start_round, min(s['ROUNDS'], s['STOP_ROUND'])):")
else: source=adapt_base(source)
source=replace_once(source,"    iterations = {name: iter(loader) for name, loader in loaders.items()}\n", "    if start_round == 0: torch.save({'round': 0, 'global_backbone': global_backbone, 'clients': states}, str(output / 'start_round0.pth'))\n    iterations = {name: iter(loader) for name, loader in loaders.items()}\n")
exec(compile(source,trainer.__file__,'exec'),trainer.__dict__);trainer.train(s)
