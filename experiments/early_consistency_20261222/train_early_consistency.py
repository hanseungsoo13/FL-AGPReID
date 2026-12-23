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


def early_patch_tokens(backbone, images, block_number):
    if backbone.cam_num != 0:raise ValueError('Early prefix expects no camera embedding')
    if not 1 <= block_number <= len(backbone.blocks):raise ValueError('Invalid teacher block')
    x=backbone.patch_embed(images)
    x=torch.cat((backbone.cls_token.expand(len(x),-1,-1),x),dim=1)
    x=backbone.pos_drop(x+backbone.pos_embed)
    for block in backbone.blocks[:block_number]:x=block(x)
    return x[:,1:,:]


def patch_consistency_loss(student, teacher):
    if student.ndim!=3 or student.shape!=teacher.shape or student.shape[1]==0:raise ValueError('Patch token shapes differ')
    return (1-F.cosine_similarity(student.float(),teacher.detach().float(),dim=-1,eps=1e-8)).mean()


def replace_once(source,old,new):
    if source.count(old)!=1:raise ValueError('Unexpected trainer source: '+old)
    return source.replace(old,new,1)


def adapt_source(source):
    source=replace_once(source,"s.get('CLIENT_SPLIT') != 'camera'", "s.get('CLIENT_SPLIT') not in ('camera', 'view')")
    source=replace_once(source,"            model.train()\n            client_trajectory =", "            early_teacher = copy.deepcopy(model.backbone).eval()\n            for parameter in early_teacher.parameters(): parameter.requires_grad_(False)\n            model.train()\n            client_trajectory =")
    source=replace_once(source,"            handles = []\n", "            handles = []\n            handles.append(model.backbone.blocks[s['EARLY_BLOCK'] - 1].register_forward_hook(lambda module, inputs, output: captured.__setitem__('early_patches', output[:, 1:, :])))\n")
    source=replace_once(source,"                    optimizer.zero_grad()\n", "                    optimizer.zero_grad()\n                    with torch.no_grad():\n                        teacher_images = (batch_data['images'] - model.pixel_mean) / model.pixel_std\n                        teacher_patches = early_patch_tokens(early_teacher, teacher_images, s['EARLY_BLOCK'])\n")
    source=replace_once(source,"                        if extra is not None: loss = loss + s['OBJECTIVE_WEIGHT'] * extra\n", "                        if extra is not None: loss = loss + s['OBJECTIVE_WEIGHT'] * extra\n                        early_loss = patch_consistency_loss(captured['early_patches'], teacher_patches)\n                        loss = loss + s['EARLY_WEIGHT'] * early_loss\n")
    source=replace_once(source,"            del model, optimizer, teacher, previous, prototypes\n", "            print('round={} client={} early_consistency={:.6f}'.format(round_no + 1, name, early_loss.item()), flush=True)\n            del early_teacher, teacher_images, teacher_patches, model, optimizer, teacher, previous, prototypes\n")
    return source


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args();s=yaml.safe_load(Path(args.config).read_text())
    if s['DATASET']!='cargo' or s['CLIENT_SPLIT']!='view' or s['METHOD']!='fedavg' or s['CAMERA_OBJECTIVE'] not in ('baseline','prototype') or s.get('VIEW_SAM','none')!='none':raise ValueError('Expected CARGO view-FedAvg baseline or prototype')
    if s['EARLY_BLOCK']!=6 or s['EARLY_WEIGHT']<0:raise ValueError('Expected nonnegative consistency at block 6')
    import fastreid.federated.training as trainer
    trainer.early_patch_tokens=early_patch_tokens;trainer.patch_consistency_loss=patch_consistency_loss
    exec(compile(adapt_source(Path(trainer.__file__).read_text()),trainer.__file__,'exec'),trainer.__dict__)
    trainer.train(s)

if __name__=='__main__':main()
