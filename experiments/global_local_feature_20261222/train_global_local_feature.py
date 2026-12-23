#!/usr/bin/env python3
"""View FedAvg with per-image current-global minus previous-local features."""
import argparse
import copy
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
import yaml
from fastreid.federated.rng import preserve_rng
from experiments.view_methods_20261220.view_trainer import adapt_source,replace_once


def make_teachers(model, previous_state):
    """Snapshot current global and previous local backbones in eval mode."""
    global_teacher=copy.deepcopy(model.backbone).eval()
    local_teacher=copy.deepcopy(model.backbone).eval()
    prefix='backbone.'
    local_backbone={k[len(prefix):]:v for k,v in previous_state.items() if k.startswith(prefix)}
    local_teacher.load_state_dict(local_backbone,strict=True)
    for teacher in (global_teacher,local_teacher):
        for parameter in teacher.parameters(): parameter.requires_grad_(False)
    return global_teacher,local_teacher


def feature_shift(model,teachers,images):
    """Use the exact same augmented image for both frozen teachers."""
    with preserve_rng(), torch.no_grad():
        normalized=(images-model.pixel_mean)/model.pixel_std
        global_features=teachers[0](normalized).flatten(1).float()
        local_features=teachers[1](normalized).flatten(1).float()
        return (global_features-local_features).detach()


def perturbed_triplet(features,labels,direction,alpha,paths):
    """Hard positive excludes the same source image; both sides get gradients."""
    features=features.flatten(1).float()
    if direction.shape != features.shape: raise ValueError('Image-specific feature shift shape mismatch')
    anchor=features+float(alpha)*direction.detach()
    dist=torch.cdist(anchor,features,p=2)
    same=labels[:,None].eq(labels[None,:])
    different=torch.tensor([[a!=b for b in paths] for a in paths],dtype=torch.bool,device=labels.device)
    positive=same & different; negative=~same
    valid=positive.any(1)&negative.any(1)
    if not valid.any(): return features.sum()*0
    hardest_pos=dist[valid].masked_fill(~positive[valid],float('-inf')).max(1).values
    hardest_neg=dist[valid].masked_fill(~negative[valid],float('inf')).min(1).values
    return F.softplus(hardest_pos-hardest_neg).mean()


def build_source(source):
    source=adapt_source(source)
    source=replace_once(source,"            if s['METHOD'] in ('fedavg', 'fedsupwa'): model.backbone.load_state_dict(global_backbone)\n", "            if s['METHOD'] in ('fedavg', 'fedsupwa'): model.backbone.load_state_dict(global_backbone)\n            feature_teachers = make_feature_teachers(model, states[name]) if round_no > 0 else None\n")
    source=replace_once(source,"            captured = {}\n            handles = []\n", "            captured = {}\n            handles = []\n            if feature_teachers is not None: handles.append(model.backbone.register_forward_hook(lambda module, inputs, output: captured.__setitem__('gl_feature', output)))\n")
    source=replace_once(source,"                    optimizer.zero_grad()\n", "                    feature_direction = feature_shift(model, feature_teachers, batch_data['images']) if feature_teachers is not None else None\n                    optimizer.zero_grad()\n")
    source=replace_once(source,"                        extra = None\n                        if objective == 'moon'", "                        extra = None if feature_direction is None else feature_perturbed_triplet(captured['gl_feature'], batch_data['targets'], feature_direction, s['VIEW_ALPHA'], batch_data['img_paths'])\n                        if extra is not None: loss = loss + s['VIEW_LAMBDA'] * extra\n                        if objective == 'moon'")
    source=replace_once(source,"                        if extra is not None: loss = loss + s['OBJECTIVE_WEIGHT'] * extra", "                        if extra is not None and objective != 'baseline': loss = loss + s['OBJECTIVE_WEIGHT'] * extra")
    source=replace_once(source,"            del model, optimizer, teacher, previous, prototypes\n", "            del model, optimizer, teacher, previous, prototypes, feature_teachers\n")
    return source


def main():
    import fastreid.federated.training as trainer
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args()
    s=yaml.safe_load(Path(args.config).read_text())
    if s.get('METHOD')!='fedavg' or s.get('CLIENT_SPLIT')!='view' or s.get('CAMERA_OBJECTIVE')!='baseline' or s.get('VIEW_SAM','none')!='none':
        raise ValueError('Expected baseline two-view FedAvg without SAM')
    trainer.make_feature_teachers=make_teachers
    trainer.feature_shift=feature_shift
    trainer.feature_perturbed_triplet=perturbed_triplet
    source=build_source(Path(trainer.__file__).read_text())
    exec(compile(source,trainer.__file__,'exec'),trainer.__dict__)
    trainer.train(s)
if __name__=='__main__':main()
