"""Reproducible cross-view feature sampling and original-space metrics."""
import os
from collections import defaultdict
import numpy as np


def select_test_samples(samples, num_ids, images_per_view, min_per_view, seed):
    if num_ids < 2 or images_per_view < 1 or min_per_view < 1 or min_per_view > images_per_view:
        raise ValueError('Need at least 2 IDs and 1 <= min_per_view <= images_per_view')
    unique = {}
    for item in sorted(samples, key=lambda x: x[0]):
        key = os.path.basename(item[0])
        if key in unique and tuple(unique[key][1:]) != tuple(item[1:]):
            raise ValueError('Duplicate filename has conflicting metadata: {}'.format(key))
        unique.setdefault(key, item)
    groups = defaultdict(lambda: {'Aerial': [], 'Ground': []})
    for item in unique.values():
        if item[3] in ('Aerial', 'Ground'): groups[item[1]][item[3]].append(item)
    eligible = sorted((pid for pid, d in groups.items() if all(len(d[v]) >= min_per_view for v in ('Aerial', 'Ground'))), key=str)
    if len(eligible) < num_ids:
        raise ValueError('Only {} IDs have at least {} images in both views; {} requested'.format(len(eligible), min_per_view, num_ids))
    rng = np.random.RandomState(seed)
    chosen = [eligible[i] for i in rng.choice(len(eligible), size=num_ids, replace=False)]
    result = []
    for pid in chosen:
        size = min(images_per_view, len(groups[pid]['Aerial']), len(groups[pid]['Ground']))
        for view in ('Aerial', 'Ground'):
            candidates = sorted(groups[pid][view], key=lambda x: x[0])
            indices = sorted(rng.choice(len(candidates), size=size, replace=False).tolist())
            result.extend(candidates[i] for i in indices)
    return result


def cross_view_metrics(features, labels, views):
    x = np.asarray(features, dtype=np.float64)
    labels, views = np.asarray(labels), np.asarray(views)
    if x.ndim != 2 or len(x) != len(labels) or len(x) != len(views):
        raise ValueError('Feature, label and view dimensions do not match')
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all() or np.any(norm == 0): raise ValueError('Features must be finite and nonzero')
    x = x / norm
    a, g = views == 'Aerial', views == 'Ground'
    if not a.any() or not g.any(): raise ValueError('Both views are required')
    sims = x[a].dot(x[g].T)
    same = labels[a, None] == labels[g][None, :]
    if not same.any() or not (~same).any(): raise ValueError('Positive and negative cross-view pairs are required')
    positive = float(sims[same].mean()); negative = float(sims[~same].mean())
    distances = []
    for pid in np.unique(labels):
        xa, xg = x[a & (labels == pid)], x[g & (labels == pid)]
        if len(xa) and len(xg): distances.append(float(np.linalg.norm(xa.mean(axis=0) - xg.mean(axis=0))))
    return {'positive_similarity': positive, 'negative_similarity': negative, 'cross_view_margin': positive - negative,
            'same_id_centroid_distance': float(np.mean(distances)), 'positive_pairs': int(same.sum()),
            'negative_pairs': int((~same).sum()), 'centroid_ids': len(distances)}


def full_test_samples(samples):
    """Unique query/gallery images for IDs represented in both views."""
    unique = {}
    for item in sorted(samples, key=lambda x: x[0]):
        key = os.path.basename(item[0])
        if key in unique and tuple(unique[key][1:]) != tuple(item[1:]):
            raise ValueError('Duplicate filename has conflicting metadata: {}'.format(key))
        unique.setdefault(key, item)
    views = defaultdict(set)
    for item in unique.values():
        if item[3] in ('Aerial', 'Ground'): views[item[1]].add(item[3])
    eligible = {pid for pid, v in views.items() if {'Aerial', 'Ground'} <= v}
    chosen = [x for x in unique.values() if x[1] in eligible and x[3] in ('Aerial', 'Ground')]
    return chosen, {'unique_images_before_filter': len(unique), 'ids_before_filter': len(views),
                    'excluded_single_view_ids': len(views) - len(eligible),
                    'excluded_images': len(unique) - len(chosen)}


def full_cross_view_metrics(features, labels, views):
    """Compute exact pair-weighted and equal-ID means without pair matrices."""
    x = np.asarray(features, dtype=np.float64)
    labels, views = np.asarray(labels), np.asarray(views)
    if x.ndim != 2 or len(x) != len(labels) or len(x) != len(views): raise ValueError('Mismatched feature dimensions')
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all() or np.any(norm == 0): raise ValueError('Features must be finite and nonzero')
    x = x / norm
    ids = np.unique(labels)
    if len(ids) < 2: raise ValueError('At least two IDs required')
    means_a, means_g, sums_a, sums_g, counts_a, counts_g = [], [], [], [], [], []
    for pid in ids:
        a=x[(labels == pid) & (views == 'Aerial')]; g=x[(labels == pid) & (views == 'Ground')]
        if not len(a) or not len(g): raise ValueError('All selected IDs must have both views')
        sa,sg=a.sum(axis=0),g.sum(axis=0)
        sums_a.append(sa);sums_g.append(sg);counts_a.append(len(a));counts_g.append(len(g));means_a.append(sa/len(a));means_g.append(sg/len(g))
    sa,sg=np.stack(sums_a),np.stack(sums_g);ma,mg=np.stack(means_a),np.stack(means_g)
    counts_a,counts_g=np.array(counts_a,dtype=np.int64),np.array(counts_g,dtype=np.int64)
    pos_sum=float(np.einsum('ij,ij->',sa,sg));pos_count=int(np.dot(counts_a,counts_g))
    total=float(sa.sum(axis=0).dot(sg.sum(axis=0)));total_count=int(counts_a.sum())*int(counts_g.sum())
    neg_count=total_count-pos_count
    pair_pos=pos_sum/pos_count;pair_neg=(total-pos_sum)/neg_count
    macro_pos=float(np.einsum('ij,ij->',ma,mg))/len(ids)
    macro_neg=float(ma.sum(axis=0).dot(mg.sum(axis=0))-np.einsum('ij,ij->',ma,mg))/(len(ids)*(len(ids)-1))
    distance=float(np.linalg.norm(ma-mg,axis=1).mean())
    return {'pair_weighted': {'positive_similarity':pair_pos,'negative_similarity':pair_neg,'cross_view_margin':pair_pos-pair_neg,'same_id_centroid_distance':distance,'positive_pairs':pos_count,'negative_pairs':neg_count,'centroid_ids':len(ids)},
            'identity_weighted': {'positive_similarity':macro_pos,'negative_similarity':macro_neg,'cross_view_margin':macro_pos-macro_neg,'same_id_centroid_distance':distance,'positive_ids':len(ids),'negative_id_pairs':len(ids)*(len(ids)-1)}}
