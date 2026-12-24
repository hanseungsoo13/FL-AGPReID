"""Retrieval metrics with explicit duplicate and same-camera handling."""
import os
import numpy as np
from .data import camera_label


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

def compute(query, gallery, qvec, gvec, dataset, batch_size=32):
    gp = np.asarray([x[1] for x in gallery]); gc = np.asarray([x[2] for x in gallery])
    gv = np.asarray([x[3] for x in gallery]); gn = np.asarray([os.path.basename(x[0]) for x in gallery])
    cameras = sorted(set(x[2] for x in query))
    gallery_cameras = sorted(set(x[2] for x in gallery))
    views = [('Aerial', 'Aerial', 'AA'), ('Ground', 'Ground', 'GG'), ('Aerial', 'Ground', 'AG'), ('Ground', 'Aerial', 'GA')]
    pairs = [(a, b, '{}-{}'.format(camera_label(a, dataset), camera_label(b, dataset))) for a in cameras for b in gallery_cameras if a != b]
    rows = {'overall': []}; totals = {'overall': len(query)}
    for a,b,k in views:
        rows[k] = []; totals[k] = sum(x[3] == a for x in query)
    for a,b,k in pairs:
        rows[k] = []; totals[k] = sum(x[2] == a for x in query)
    for start in range(0, len(query), batch_size):
        distances = 1.0 - qvec[start:start+batch_size] @ gvec.T
        for dist, (path, pid, cam, view) in zip(distances, query[start:start+batch_size]):
            valid = (gn != os.path.basename(path)) & ~((gp == pid) & (gc == cam))
            selections = [('overall', valid)]
            selections.extend((k, valid & (gv == b)) for a,b,k in views if view == a)
            selections.extend((k, valid & (gc == b)) for a,b,k in pairs if cam == a)
            for key, keep in selections:
                indices = np.flatnonzero(keep)
                order = indices[np.argsort(dist[indices])]
                positions = np.flatnonzero(gp[order] == pid)
                if positions.size:
                    n = len(positions)
                    rows[key].append((int(positions[0] + 1), float(np.mean(np.arange(1, n+1)/(positions+1))), float(n/(positions[-1]+1))))
        if start % 1024 == 0: print('queries {}/{}'.format(start, len(query)), flush=True)
    def summary(key):
        values = np.asarray(rows[key]); count = len(values)
        out = {'valid_queries': count, 'invalid_queries': totals[key]-count}
        for k in (1,5,10): out['rank{}'.format(k)] = float(np.mean(values[:,0] <= k)) if count else None
        out['mAP'] = float(np.mean(values[:,1])) if count else None
        out['mINP'] = float(np.mean(values[:,2])) if count else None
        return out
    return {'split': 'official_test', 'models': 'global', 'exclude_same_camera': True, 'overall': summary('overall'),
            'camera_pairs': {k: summary(k) for _,_,k in pairs}, 'view_protocols': {k: summary(k) for _,_,k in views}}
