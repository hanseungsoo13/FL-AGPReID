"""Legacy-compatible frozen-teacher feature perturbation operations."""
import copy
import torch
import torch.nn.functional as F
from .rng import preserve_rng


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
