#!/usr/bin/env python3
"""Reuse FedAvg trainer while retaining early ViT blocks per view client."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import yaml
from fastreid.federated.partial_aggregation import compose_client_backbone, aggregate_shared_backbone


def replace_once(source,old,new):
    if source.count(old)!=1:raise ValueError('Unexpected trainer source: '+old)
    return source.replace(old,new,1)


def adapt_source(source):
    source=replace_once(source,"if s['METHOD'] in ('fedavg', 'fedsupwa'): model.backbone.load_state_dict(global_backbone)",
      "if s['METHOD'] in ('fedavg', 'fedsupwa'): model.backbone.load_state_dict(compose_client_backbone(global_backbone, {k[len('backbone.'):]: v for k, v in states[name].items() if k.startswith('backbone.')}, {i - 1 for i in s['LOCAL_BLOCKS']}))")
    source=replace_once(source,"global_backbone = weighted_average(backs, fedavg_weights([sizes[n] for n in clients], aggregation_weighting))",
      "global_backbone = aggregate_shared_backbone(global_backbone, backs, fedavg_weights([sizes[n] for n in clients], aggregation_weighting), {i - 1 for i in s['LOCAL_BLOCKS']})")
    return source


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args();s=yaml.safe_load(Path(args.config).read_text())
    if s['DATASET']!='cargo' or s['METHOD']!='fedavg' or s['CLIENT_SPLIT']!='view' or s.get('CAMERA_OBJECTIVE')!='baseline' or s.get('VIEW_SAM','none')!='none':raise ValueError('Expected CARGO two-view baseline FedAvg')
    if s['LOCAL_BLOCKS']!=[1,2,3,4,5,6]:raise ValueError('Expected local blocks 1–6')
    import fastreid.federated.training as trainer
    trainer.compose_client_backbone=compose_client_backbone;trainer.aggregate_shared_backbone=aggregate_shared_backbone
    exec(compile(adapt_source(Path(trainer.__file__).read_text()),trainer.__file__,'exec'),trainer.__dict__)
    trainer.train(s)

if __name__=='__main__':main()
