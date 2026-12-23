#!/usr/bin/env python3
"""Existing local prototype contrast combined with global-local feature triplet."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import yaml
from experiments.view_methods_20261220.view_trainer import adapt_source, replace_once
from experiments.global_local_feature_20261222.train_global_local_feature import make_teachers, feature_shift, perturbed_triplet


def build_source(source):
    source=adapt_source(source)
    source=replace_once(source,"            if s['METHOD'] in ('fedavg', 'fedsupwa'): model.backbone.load_state_dict(global_backbone)\n", "            if s['METHOD'] in ('fedavg', 'fedsupwa'): model.backbone.load_state_dict(global_backbone)\n            feature_teachers = make_feature_teachers(model, states[name]) if round_no > 0 else None\n")
    source=replace_once(source,"            handles = []\n", "            handles = []\n            if feature_teachers is not None: handles.append(model.backbone.register_forward_hook(lambda module, inputs, output: captured.__setitem__('gl_feature', output)))\n")
    source=replace_once(source,"                    optimizer.zero_grad()\n", "                    feature_direction = feature_shift(model, feature_teachers, batch_data['images']) if feature_teachers is not None else None\n                    optimizer.zero_grad()\n")
    source=replace_once(source,"                        if extra is not None: loss = loss + s['OBJECTIVE_WEIGHT'] * extra\n", "                        if extra is not None: loss = loss + s['OBJECTIVE_WEIGHT'] * extra\n                        feature_extra = None if feature_direction is None else feature_perturbed_triplet(captured['gl_feature'], batch_data['targets'], feature_direction, s['VIEW_ALPHA'], batch_data['img_paths'])\n                        if feature_extra is not None: loss = loss + s['VIEW_LAMBDA'] * feature_extra\n")
    source=replace_once(source,"            del model, optimizer, teacher, previous, prototypes\n", "            print('round={} client={} prototype_loss={} feature_loss={}'.format(round_no + 1, name, 'none' if extra is None else '{:.4f}'.format(extra.item()), 'none' if feature_extra is None else '{:.4f}'.format(feature_extra.item())), flush=True)\n            del model, optimizer, teacher, previous, prototypes, feature_teachers\n")
    return source


def main():
    import fastreid.federated.training as trainer
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args()
    s=yaml.safe_load(Path(args.config).read_text())
    if s['METHOD']!='fedavg' or s['CLIENT_SPLIT']!='view' or s['CAMERA_OBJECTIVE']!='prototype' or s.get('VIEW_SAM','none')!='none':
        raise ValueError('Expected two-view FedAvg with prototype objective and no SAM')
    if not 1<=s['STOP_ROUND']<=s['ROUNDS']:raise ValueError('Invalid STOP_ROUND')
    trainer.make_feature_teachers=make_teachers
    trainer.feature_shift=feature_shift
    trainer.feature_perturbed_triplet=perturbed_triplet
    source=build_source(Path(trainer.__file__).read_text())
    exec(compile(source,trainer.__file__,'exec'),trainer.__dict__)
    trainer.train(s)
if __name__=='__main__':main()
