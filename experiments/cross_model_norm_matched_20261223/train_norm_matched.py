#!/usr/bin/env python3
"""Cross-model image perturbations matched to per-image Global-Local norms."""
import argparse
import copy
import functools
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
import yaml
from fastreid.federated.rng import preserve_rng
from experiments.cross_model_feature_20261222.train_cross_model_feature import make_cross_teachers,build_cross_source,perturbed_triplet


def make_matched_teachers(model, previous_states, name):
    """Return frozen previous-round (opposite, own) and current global backbones."""
    opposite,own=make_cross_teachers(model,previous_states,name)
    global_teacher=copy.deepcopy(model.backbone).eval()
    for p in global_teacher.parameters():p.requires_grad_(False)
    return opposite,own,global_teacher


def match_norm(cross,global_local,eps=1e-12):
    """Apply per-image target norm; a zero cross direction remains zero."""
    if cross.shape != global_local.shape or cross.ndim != 2:raise ValueError('Expected paired 2D feature vectors')
    if eps <= 0:raise ValueError('eps must be positive')
    norm_cross=cross.norm(dim=1,keepdim=True)
    norm_gl=global_local.norm(dim=1,keepdim=True)
    return (cross * (norm_gl / (norm_cross + eps))).detach()


def matched_feature_shift(model,teachers,images,eps=1e-12):
    with preserve_rng(),torch.no_grad():
        normalized=(images-model.pixel_mean)/model.pixel_std
        opposite=teachers[0](normalized).flatten(1).float()
        own=teachers[1](normalized).flatten(1).float()
        global_features=teachers[2](normalized).flatten(1).float()
        return match_norm(opposite-own,global_features-own,eps)


def main():
    import fastreid.federated.training as trainer
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args()
    s=yaml.safe_load(Path(args.config).read_text());eps=float(s.get('NORM_EPS',1e-12))
    if s.get('METHOD')!='fedavg' or s.get('CLIENT_SPLIT')!='view' or s.get('CAMERA_OBJECTIVE')!='baseline' or s.get('VIEW_SAM','none')!='none':
        raise ValueError('Expected baseline two-view FedAvg without SAM')
    if eps <= 0:raise ValueError('NORM_EPS must be positive')
    trainer.make_cross_teachers=make_matched_teachers
    trainer.feature_shift=functools.partial(matched_feature_shift,eps=eps)
    trainer.feature_perturbed_triplet=perturbed_triplet
    source=build_cross_source(Path(trainer.__file__).read_text())
    exec(compile(source,trainer.__file__,'exec'),trainer.__dict__);trainer.train(s)
if __name__=='__main__':main()
