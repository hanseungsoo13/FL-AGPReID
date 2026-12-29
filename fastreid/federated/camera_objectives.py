"""Camera-client objectives; see experiment YAMLs for method adaptations."""
import torch
import torch.nn.functional as F


def moon_loss(current, global_feature, previous, temperature):
    positive = F.cosine_similarity(current.float(), global_feature.float(), dim=1)
    negative = F.cosine_similarity(current.float(), previous.float(), dim=1)
    logits = torch.stack((positive, negative), dim=1) / temperature
    return F.cross_entropy(logits, torch.zeros(current.size(0), dtype=torch.long, device=current.device))


def prototype_loss(features, labels, prototypes, temperature):
    logits = torch.mm(F.normalize(features.float(), dim=1), F.normalize(prototypes.float(), dim=1).t()) / temperature
    return F.cross_entropy(logits, labels)


def average_prototypes(prototypes, labels):
    """Average each identity's client prototypes, giving every client equal weight.

    prototypes: client -> (local classes, dim) tensor
    labels: client -> {identity: row in that client's tensor}
    Returns identity -> (dim,) tensor. All prototypes must come from one encoder.
    """
    collected = {}
    for client in sorted(prototypes):
        for pid, row in labels[client].items():
            collected.setdefault(pid, []).append(prototypes[client][row])
    return {pid: torch.stack(rows).mean(dim=0) for pid, rows in collected.items()}


def snapshot_view_teachers(states, global_backbone, round_no):
    """Capture round-start local backbones before sequential client updates."""
    if set(states) != {'Aerial', 'Ground'}:
        raise ValueError('Dual prototype requires Aerial and Ground clients')
    if round_no == 0:
        return {name: dict(global_backbone) for name in states}
    return {name: {k[len('backbone.'):]: v for k, v in state.items() if k.startswith('backbone.')}
            for name, state in states.items()}


def dual_prototype_loss(features, labels, same_prototypes, opposite_prototypes, temperature):
    return 0.5 * (prototype_loss(features, labels, same_prototypes.detach(), temperature)
                  + prototype_loss(features, labels, opposite_prototypes.detach(), temperature))


def relaxed_contrastive_loss(features, labels, temperature, threshold, beta):
    # Official FedRCL defaults: one hardest same-class positive, two hardest
    # different-class negatives, plus intra-class thresholding penalty.
    features = F.normalize(features.float(), dim=1)
    sim = torch.mm(features, features.t())
    same = labels[:, None].eq(labels[None, :])
    diagonal = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positive = sim.masked_fill(~same, float('inf')).min(dim=1)[0]
    negative = sim.masked_fill(same, float('-inf')).topk(min(2, len(labels)), dim=1)[0]
    scl = torch.logsumexp(torch.cat((positive[:, None], negative), 1) / temperature, dim=1) - positive / temperature
    close = sim.masked_fill(~(same & ~diagonal), float('inf')).min(dim=1)[0]
    close = torch.where(close >= threshold, close, torch.full_like(close, -1.0))
    close = torch.where(torch.isfinite(close), close, torch.full_like(close, -1.0))
    self_sim = sim.diag()
    penalty = F.softplus((close - self_sim) / temperature)
    return (scl + beta * penalty).mean()
