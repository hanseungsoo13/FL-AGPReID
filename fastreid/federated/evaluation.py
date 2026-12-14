"""Retrieval metrics with explicit duplicate and same-camera handling."""
import os
import numpy as np


def retrieval_metrics(distances, query, gallery, exclude_same_camera=True):
    distances = np.asarray(distances)
    if distances.shape != (len(query), len(gallery)):
        raise ValueError('Distance matrix and sample counts do not match')
    aps, inps, ranks = [], [], []
    for row, (path, pid, cam, _) in zip(distances, query):
        order = np.argsort(row)
        matches = []
        for index in order:
            gpath, gpid, gcam, _ = gallery[index]
            # The distributed dataset duplicates images across split directories.
            if os.path.basename(path) == os.path.basename(gpath):
                continue
            if exclude_same_camera and pid == gpid and cam == gcam:
                continue
            matches.append(pid == gpid)
        positions = np.flatnonzero(matches)
        if not len(positions):
            continue
        ranks.append(positions[0] + 1)
        aps.append(np.mean(np.arange(1, len(positions) + 1) / (positions + 1)))
        inps.append(len(positions) / (positions[-1] + 1))
    result = {'valid_queries': len(aps), 'invalid_queries': len(query) - len(aps)}
    for k in (1, 5, 10):
        result['rank{}'.format(k)] = float(np.mean(np.asarray(ranks) <= k)) if ranks else None
    result['mAP'] = float(np.mean(aps)) if aps else None
    result['mINP'] = float(np.mean(inps)) if inps else None
    return result
