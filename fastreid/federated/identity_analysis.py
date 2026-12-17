"""Feature-space diagnostics; pair indices are shared across compared models."""
from collections import defaultdict
import numpy as np


def sample_pairs(labels, views, count, seed=42):
    labels, views = np.asarray(labels), np.asarray(views)
    rng = np.random.RandomState(seed)
    groups = defaultdict(lambda: {'Aerial': [], 'Ground': []})
    for i, (pid, view) in enumerate(zip(labels, views)):
        if view in ('Aerial', 'Ground'):
            groups[pid][view].append(i)
    result = {}
    for same_view in (True, False):
        candidates, weights = [], []
        for group in groups.values():
            a, g = group['Aerial'], group['Ground']
            if same_view:
                for items in (a, g):
                    if len(items) >= 2:
                        candidates.append((items, items)); weights.append(len(items) * (len(items) - 1))
            elif a and g:
                candidates.append((a, g)); weights.append(len(a) * len(g))
        if not candidates:
            raise ValueError('No valid positive pairs')
        selected = rng.choice(len(candidates), size=count, p=np.asarray(weights, dtype=float) / sum(weights))
        left, right = np.empty(count, dtype=int), np.empty(count, dtype=int)
        for group_index in np.unique(selected):
            mask = np.flatnonzero(selected == group_index)
            a, b = candidates[group_index]
            ai = rng.randint(len(a), size=len(mask))
            if same_view:
                bi = rng.randint(len(b) - 1, size=len(mask)); bi += bi >= ai
            else:
                bi = rng.randint(len(b), size=len(mask))
            left[mask], right[mask] = np.asarray(a)[ai], np.asarray(b)[bi]
        result[('same' if same_view else 'cross') + '_positive'] = (left, right)
        if same_view:
            all_indices = np.flatnonzero(np.isin(views, ['Aerial', 'Ground']))
            i, j = rng.choice(all_indices, count), rng.choice(all_indices, count)
            bad = (labels[i] == labels[j]) | (views[i] != views[j])
            while bad.any():
                i[bad], j[bad] = rng.choice(all_indices, bad.sum()), rng.choice(all_indices, bad.sum())
                bad = (labels[i] == labels[j]) | (views[i] != views[j])
        else:
            a, g = np.flatnonzero(views == 'Aerial'), np.flatnonzero(views == 'Ground')
            i, j = rng.choice(a, count), rng.choice(g, count)
            bad = labels[i] == labels[j]
            while bad.any():
                i[bad], j[bad] = rng.choice(a, bad.sum()), rng.choice(g, bad.sum())
                bad = labels[i] == labels[j]
        result[('same' if same_view else 'cross') + '_negative'] = (i, j)
    return result


def nearest_margin(similarities, positive_mask):
    values, positives = np.asarray(similarities), np.asarray(positive_mask, dtype=bool)
    if not positives.any() or positives.all():
        raise ValueError('Both valid positive and negative candidates are required')
    return float(values[positives].max() - values[~positives].max())


def retrieval_diagnostics(similarities, positive_mask, valid_mask):
    values = np.asarray(similarities)
    positives = np.asarray(positive_mask, dtype=bool)
    valid = np.asarray(valid_mask, dtype=bool)
    if not np.any(positives & valid) or not np.any(~positives & valid):
        return None
    indices = np.flatnonzero(valid)
    order = indices[np.argsort(-values[indices])]
    positions = np.flatnonzero(positives[order])
    return {'margin': nearest_margin(values[valid], positives[valid]),
            'rank1': float(positives[order[0]]),
            'mAP': float(np.mean(np.arange(1, len(positions) + 1) / (positions + 1))),
            'top10': order[:10].tolist()}


def linear_cka(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
        raise ValueError('Aligned two-dimensional feature arrays required')
    x = x - x.mean(axis=0); y = y - y.mean(axis=0)
    xy, xx, yy = x.T @ y, x.T @ x, y.T @ y
    denominator = np.linalg.norm(xx) * np.linalg.norm(yy)
    if denominator == 0:
        raise ValueError('CKA requires non-constant features')
    return float(np.square(xy).sum() / denominator)
