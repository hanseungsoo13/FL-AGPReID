"""Reproducible within-identity, equal-count view exchange."""
import random
from collections import Counter, defaultdict

def mixed_clients(items, seed):
    by_id = defaultdict(lambda: {'Aerial': [], 'Ground': []})
    for item in items:
        by_id[item[1]][item[3]].append(item)
    rng = random.Random(seed)
    result = {'Aerial': [], 'Ground': []}
    exchanged = 0
    for pid in sorted(by_id):
        a = list(by_id[pid]['Aerial']); g = list(by_id[pid]['Ground'])
        rng.shuffle(a); rng.shuffle(g)
        n = min(len(a) // 2, len(g) // 2)
        result['Aerial'].extend(a[n:] + g[:n])
        result['Ground'].extend(g[n:] + a[:n])
        exchanged += n
    audit = {'seed': seed, 'exchanged_per_direction': exchanged, 'clients': {}}
    for name in ('Aerial', 'Ground'):
        by_client_id = defaultdict(set)
        for item in result[name]: by_client_id[item[1]].add(item[3])
        counts = Counter(item[3] for item in result[name])
        mixed = sum(len(views) == 2 for views in by_client_id.values())
        audit['clients'][name] = {'images': len(result[name]), 'ids': len(by_client_id), 'mixed_ids': mixed, 'mixed_id_fraction': mixed / len(by_client_id), 'views': dict(counts)}
        assert Counter(x[1] for x in result[name]) == Counter(x[1] for x in items if x[3] == name)
    assert Counter(result['Aerial'] + result['Ground']) == Counter(items)
    return result, audit
