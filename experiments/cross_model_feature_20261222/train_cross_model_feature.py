#!/usr/bin/env python3
"""View FedAvg with opposite-local minus own-local per-image features."""
import argparse
import copy
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import yaml
from experiments.view_methods_20261220.view_trainer import replace_once
from experiments.global_local_feature_20261222.train_global_local_feature import build_source,feature_shift,perturbed_triplet


def make_cross_teachers(model, previous_states, name):
    """Return frozen previous-round (opposite, own) local backbones."""
    if set(previous_states) != {'Aerial','Ground'} or name not in previous_states:
        raise ValueError('Cross-model perturbation requires Aerial and Ground clients')
    other='Ground' if name=='Aerial' else 'Aerial'
    teachers=[]
    for client in (other,name):
        teacher=copy.deepcopy(model.backbone).eval()
        prefix='backbone.'
        backbone={k[len(prefix):]:v for k,v in previous_states[client].items() if k.startswith(prefix)}
        teacher.load_state_dict(backbone,strict=True)
        for param in teacher.parameters(): param.requires_grad_(False)
        teachers.append(teacher)
    return tuple(teachers)


def build_cross_source(source):
    source=build_source(source)
    source=replace_once(source,"        round_start_global = global_backbone\n", "        round_start_global = global_backbone\n        round_previous_states = dict(states)\n")
    source=replace_once(source,"feature_teachers = make_feature_teachers(model, states[name]) if round_no > 0 else None", "feature_teachers = make_cross_teachers(model, round_previous_states, name) if round_no > 0 else None")
    return source


def main():
    import fastreid.federated.training as trainer
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args()
    s=yaml.safe_load(Path(args.config).read_text())
    if s.get('METHOD')!='fedavg' or s.get('CLIENT_SPLIT')!='view' or s.get('CAMERA_OBJECTIVE')!='baseline' or s.get('VIEW_SAM','none')!='none':
        raise ValueError('Expected baseline two-view FedAvg without SAM')
    trainer.make_cross_teachers=make_cross_teachers
    trainer.feature_shift=feature_shift
    trainer.feature_perturbed_triplet=perturbed_triplet
    source=build_cross_source(Path(trainer.__file__).read_text())
    exec(compile(source,trainer.__file__,'exec'),trainer.__dict__)
    trainer.train(s)
if __name__=='__main__':main()
