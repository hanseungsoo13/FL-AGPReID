"""Legacy early patch-token teacher and consistency loss."""
import torch
import torch.nn.functional as F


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
