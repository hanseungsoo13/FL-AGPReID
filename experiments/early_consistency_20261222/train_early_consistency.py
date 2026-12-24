#!/usr/bin/env python3
"""FedAvg with frozen global-teacher L6 patch consistency and optional prototype loss."""
import argparse
import copy
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
import yaml
from fastreid.federated.early_consistency import early_patch_tokens, patch_consistency_loss










def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args();s=yaml.safe_load(Path(args.config).read_text())
    if s['DATASET']!='cargo' or s['CLIENT_SPLIT']!='view' or s['METHOD']!='fedavg' or s['CAMERA_OBJECTIVE'] not in ('baseline','prototype') or s.get('VIEW_SAM','none')!='none':raise ValueError('Expected CARGO view-FedAvg baseline or prototype')
    if s['EARLY_BLOCK']!=6 or s['EARLY_WEIGHT']<0:raise ValueError('Expected nonnegative consistency at block 6')
    import fastreid.federated.training as trainer
    trainer.train(s)

if __name__=='__main__':main()
