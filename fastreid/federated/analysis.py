"""Model and query-level analysis using the same exclusions as retrieval_metrics."""
import os
import numpy as np
import torch


def parameter_drift(reference, target, other=None):
    groups = {}
    for key in reference:
        parts = key.split('.')
        if len(parts) < 3 or parts[0] != 'blocks' or not parts[1].isdigit():
            continue
        group = '.'.join(parts[:2])
        ref = reference[key].detach().float().cpu()
        lhs = target[key].detach().float().cpu()
        rhs = ref if other is None else other[key].detach().float().cpu()
        numerator, denominator = groups.get(group, (0., 0.))
        groups[group] = (numerator + (lhs-rhs).square().sum().item(), denominator + ref.square().sum().item())
    return {name: np.sqrt(numerator)/(np.sqrt(denominator)+1e-12) for name,(numerator,denominator) in groups.items()}


def gallery_metadata(gallery):
    return (np.asarray([x[1] for x in gallery]), np.asarray([x[2] for x in gallery]),
            np.asarray([os.path.basename(x[0]) for x in gallery]))

def query_metrics(query, gallery, similarity, metadata=None, distance=None):
    path, pid, camera, _ = query
    if metadata is None:
        metadata = gallery_metadata(gallery)
    gpid, gcam, names = metadata
    keep = (names != os.path.basename(path)) & ~((gpid == pid) & (gcam == camera))
    positive = keep & (gpid == pid); negative = keep & (gpid != pid)
    if not positive.any() or not negative.any(): return None
    pos, neg = similarity[positive], similarity[negative]
    order = np.argsort(1-similarity if distance is None else distance)
    order = order[keep[order]]
    matches = (gpid[order] == pid)
    positions = np.flatnonzero(matches)
    best_pos, best_neg = float(pos.max()), float(neg.max())
    return {'positive_mean':float(pos.mean()), 'negative_mean':float(neg.mean()),
            'margin':float(pos.mean()-neg.mean()), 'hard_margin':float(pos.mean()-best_neg),
            'r1_margin':best_pos-best_neg, 'tie':best_pos==best_neg,
            'rank1':bool(matches[0]), 'ap':float(np.mean(np.arange(1,len(positions)+1)/(positions+1))),
            'positives':int(len(pos)), 'negatives':int(len(neg))}


def transitions(baseline, candidate):
    if len(baseline) != len(candidate): raise ValueError('Query lists differ')
    result = dict(preserved=0, improved=0, degraded=0, unresolved=0)
    for before, after in zip(baseline,candidate):
        result['preserved' if before and after else 'degraded' if before else 'improved' if after else 'unresolved'] += 1
    return result
