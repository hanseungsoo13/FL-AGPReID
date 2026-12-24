#!/usr/bin/env python3
"""Reuse FedAvg trainer while retaining early ViT blocks per view client."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import yaml
from fastreid.federated.partial_aggregation import compose_client_backbone, aggregate_shared_backbone






def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args();s=yaml.safe_load(Path(args.config).read_text())
    if s['DATASET']!='cargo' or s['METHOD']!='fedavg' or s['CLIENT_SPLIT']!='view' or s.get('CAMERA_OBJECTIVE')!='baseline' or s.get('VIEW_SAM','none')!='none':raise ValueError('Expected CARGO two-view baseline FedAvg')
    if s['LOCAL_BLOCKS']!=[1,2,3,4,5,6]:raise ValueError('Expected local blocks 1–6')
    import fastreid.federated.training as trainer
    trainer.train(s)

if __name__=='__main__':main()
