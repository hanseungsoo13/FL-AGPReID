#!/usr/bin/env python3
"""Feature-space analysis for reconstructed one-round CARGO interventions."""
import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.cargo_update_decomposition import split_update
from tools.eval_camera_fl import extract


def load_variant_states(cfg):
    base = torch.load(cfg['BASE_CHECKPOINT'], map_location='cpu')
    resumed = torch.load(cfg['UPDATE_CHECKPOINT'], map_location='cpu')
    if resumed['round'] != base['round'] + 1:
        raise ValueError('Expected a one-round reconstructed update')
    sizes = resumed['sizes']
    wa = sizes['Aerial'] / sum(sizes.values())
    wb = sizes['Ground'] / sum(sizes.values())
    clients = {n: {k[len('backbone.'):]: v for k, v in resumed['clients'][n].items()
                   if k.startswith('backbone.')}
               for n in ('Aerial', 'Ground')}
    ref = base['global_backbone']
    fed = resumed['global_backbone']
    components = {'agree': {}, 'conflict': {}, 'neutral': {}}
    for key, x in ref.items():
        if not x.is_floating_point():
            for comp in components.values():
                comp[key] = x
            continue
        a = clients['Aerial'][key].float() - x.float()
        g = clients['Ground'][key].float() - x.float()
        co = split_update(a, g, wa, wb)
        for name, value in zip(('agree', 'conflict', 'neutral'), co):
            components[name][key] = value
    norms = {name: sum(float(t.double().square().sum()) for t in values.values()
                       if t.is_floating_point()) ** .5
             for name, values in components.items()}
    full_norm = sum(float((fed[k].float() - ref[k].float()).double().square().sum())
                    for k in ref if ref[k].is_floating_point()) ** .5
    states = {'before': ref, 'full': fed}
    for name in ('agree', 'conflict'):
        scale = full_norm / norms[name] if norms[name] else 1.0
        for suffix, factor in (('raw', 1.0), ('equal_norm', scale)):
            states[name + '_' + suffix] = {
                k: (ref[k] + components[name][k] * factor
                    if ref[k].is_floating_point() else ref[k]) for k in ref}
    for beta in (.5, 2.0):
        raw = {k: (ref[k] + components['agree'][k] + beta * components['conflict'][k]
                   + components['neutral'][k] if ref[k].is_floating_point() else ref[k])
               for k in ref}
        norm = sum(float((raw[k].float() - ref[k].float()).double().square().sum())
                   for k in ref if ref[k].is_floating_point()) ** .5
        scale = full_norm / norm if norm else 1.0
        states['beta_' + str(beta) + '_equal_norm'] = {
            k: (ref[k] + (raw[k].float() - ref[k].float()) * scale
                if ref[k].is_floating_point() else ref[k]) for k in ref}
    return base, resumed, states, {'full_update_norm': full_norm, 'component_norms': norms}


def protocol_rows(items, qvec, gallery, gvec, qview, gview, device):
    gi = np.asarray([i for i, row in enumerate(gallery) if row[3] == gview], dtype=int)
    qi = np.asarray([i for i, row in enumerate(items) if row[3] == qview], dtype=int)
    selected = [gallery[i] for i in gi]
    qmat = torch.as_tensor(qvec[qi], device=device)
    gmat = torch.as_tensor(gvec[gi], device=device)
    mat = (1.0 - qmat @ gmat.T).cpu().numpy()
    gp = np.asarray([row[1] for row in selected])
    gc = np.asarray([row[2] for row in selected])
    gn = np.asarray([os.path.basename(row[0]) for row in selected])
    records = []
    for local_i, item_i in enumerate(qi):
        q = items[int(item_i)]
        valid = (gn != os.path.basename(q[0])) & ~((gp == q[1]) & (gc == q[2]))
        pos = mat[local_i, valid & (gp == q[1])]
        neg = mat[local_i, valid & (gp != q[1])]
        if pos.size and neg.size:
            valid_dist = mat[local_i, valid]
            valid_pids = gp[valid]
            order = np.argsort(valid_dist)
            positions = np.flatnonzero(valid_pids[order] == q[1])
            num_pos = len(positions)
            records.append({'key': (q[0], q[1], q[2], q[3]),
                            'mean_pos': float(pos.mean()), 'hard_pos': float(pos.max()),
                            'mean_neg': float(neg.mean()), 'hard_neg': float(neg.min()),
                            'top5_neg': float(np.partition(neg, min(4, len(neg)-1))[:min(5, len(neg))].mean()),
                            'rank1_margin': float(neg.min() - pos.min()),
                            'hard_margin': float(neg.min() - pos.max()),
                            'mean_margin': float(neg.min() - pos.mean()),
                            'rank1': float(positions[0] < 1),
                            'rank5': float(positions[0] < 5),
                            'rank10': float(positions[0] < 10),
                            'mAP': float(np.mean(np.arange(1, num_pos + 1) / (positions + 1))),
                            'mINP': float(num_pos / (positions[-1] + 1))})
    return records


def summarize_records(records):
    out = {'queries': len(records)}
    keys = ('mean_pos', 'hard_pos', 'mean_neg', 'hard_neg', 'top5_neg',
            'rank1_margin', 'hard_margin', 'mean_margin', 'rank1', 'rank5', 'rank10', 'mAP', 'mINP')
    for key in keys:
        a = np.asarray([r[key] for r in records], dtype=float)
        out[key] = {'mean': float(a.mean()), 'median': float(np.median(a))}
    margins = np.asarray([r['rank1_margin'] for r in records])
    out['rank1_margin_positive_rate'] = float((margins > 0).mean())
    return out


def paired_bootstrap(current, before, draws=2000, seed=1234):
    rng = np.random.default_rng(seed)
    c = {r['key']: r['rank1_margin'] for r in current}
    b = {r['key']: r['rank1_margin'] for r in before}
    keys = sorted(set(c) & set(b))
    delta = np.asarray([c[k] - b[k] for k in keys], dtype=float)
    if not len(delta):
        return {'n': 0, 'mean_delta': None, 'ci95': [None, None], 'improved_rate': None}
    boot = np.asarray([rng.choice(delta, size=len(delta), replace=True).mean()
                       for _ in range(draws)])
    return {'n': len(delta), 'mean_delta': float(delta.mean()),
            'ci95': [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
            'improved_rate': float((delta > 0).mean()),
            'per_query_delta': [{'path': str(k[0]), 'pid': int(k[1]), 'camera': int(k[2]),
                                 'view': str(k[3]), 'margin_delta': float(v)}
                                for k, v in zip(keys, delta)]}


def feature_auxiliary(items, vectors, seed=42):
    ids = sorted(set(x[1] for x in items))
    views = ('Aerial', 'Ground')
    prototypes = {}
    variance = {}
    center = {}
    for view in views:
        center_idx = [i for i, row in enumerate(items) if row[3] == view]
        center[view] = F.normalize(vectors[center_idx].mean(0), dim=0) if center_idx else None
        for pid in ids:
            idx = [i for i, row in enumerate(items) if row[1] == pid and row[3] == view]
            if idx:
                p = F.normalize(vectors[idx].mean(0), dim=0)
                prototypes[(pid, view)] = p
                variance[(pid, view)] = float((1.0 - vectors[idx] @ p).mean())
    common = [pid for pid in ids if (pid, 'Aerial') in prototypes and (pid, 'Ground') in prototypes]
    gaps, nearest, margins = [], [], []
    for pid in common:
        p = prototypes[(pid, 'Aerial')]
        allg = torch.stack([prototypes[(other, 'Ground')] for other in common])
        ds = 1.0 - allg @ p
        at = common.index(pid)
        gaps.append(float(ds[at]))
        nd = torch.cat((ds[:at], ds[at+1:]))
        nearest.append(float(nd.min()) if nd.numel() else float('nan'))
        margins.append(float(nd.min() - ds[at]) if nd.numel() else float('nan'))
    center_gap = (float(1 - center['Aerial'] @ center['Ground'])
                  if center['Aerial'] is not None and center['Ground'] is not None else None)
    x, y, groups = [], [], []
    for i, row in enumerate(items):
        if row[3] in views:
            x.append(vectors[i].numpy()); y.append(1 if row[3] == 'Aerial' else 0); groups.append(row[1])
    rng = random.Random(seed); shuffled = ids[:]; rng.shuffle(shuffled)
    cutoff = max(1, int(len(shuffled) * .7)); train_ids = set(shuffled[:cutoff]); test_ids = set(shuffled[cutoff:])
    train = np.asarray([g in train_ids for g in groups]); test = np.asarray([g in test_ids for g in groups])
    clf = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=seed)
    clf.fit(np.asarray(x)[train], np.asarray(y)[train])
    prob = clf.predict_proba(np.asarray(x)[test])[:, 1]
    pred = (prob >= .5).astype(int); truth = np.asarray(y)[test]
    return {'prototype': {'common_test_ids': len(common),
                          'cross_view_same_id_distance_mean': float(np.mean(gaps)) if gaps else None,
                          'cross_view_hard_negative_distance_mean': float(np.mean(nearest)) if nearest else None,
                          'cross_view_prototype_margin_mean': float(np.mean(margins)) if margins else None,
                          'intra_id_feature_variance_aerial_mean': float(np.mean([v for (p, view), v in variance.items() if view == 'Aerial'])) if any(view == 'Aerial' for _, view in variance) else None,
                          'intra_id_feature_variance_ground_mean': float(np.mean([v for (p, view), v in variance.items() if view == 'Ground'])) if any(view == 'Ground' for _, view in variance) else None,
                          'aerial_ground_center_distance': center_gap},
            'view_probe': {'seed': seed, 'train_ids': len(train_ids), 'test_ids': len(test_ids),
                           'test_images': int(test.sum()),
                           'balanced_accuracy': float(balanced_accuracy_score(truth, pred)),
                           'auc': float(roc_auc_score(truth, prob))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config-file', default='experiments/view_methods_20261220/cargo_feature_space_analysis_20261221.yml')
    args = ap.parse_args()
    run_cfg = yaml.safe_load(Path(args.config_file).read_text())
    root = Path('experiments/view_methods_20261220')
    outroot = Path(run_cfg['OUTPUT']); outroot.mkdir(parents=True, exist_ok=True)
    draws = int(run_cfg.get('BOOTSTRAP_DRAWS', 2000))
    seed = int(run_cfg.get('SEED', 1234))
    probe_seed = int(run_cfg.get('VIEW_PROBE_SEED', 42))
    all_results = {}
    for case in run_cfg['CASES']:
        kind, rnd = case.rstrip('2040'), int(case[-2:])
        cfgpath = root / 'cargo_{}_beta_base{}_20261221.yml'.format(kind, rnd)
        cfg = yaml.safe_load(cfgpath.read_text())
        cfg['DEVICE'] = 'cuda:0'
        base, resumed, states, norms = load_variant_states(cfg)
        settings = dict(base['settings']); settings['DEVICE'] = 'cuda:0'
        train, query, gallery = load_data(settings)
        nclass = next(iter(base['clients'].values()))['heads.weight'].shape[0]
        model_cfg = make_cfg(settings, nclass, False)
        model = build_model(model_cfg); model.eval()
        image_format = None
        items = query + gallery
        cache = {}
        results = {'case': case, 'base_round': base['round'], 'reconstructed_round': resumed['round'],
                   'checkpoints': {'base': cfg['BASE_CHECKPOINT'], 'update': cfg['UPDATE_CHECKPOINT']},
                   'norms': norms, 'protocols': {}, 'auxiliary': {}, 'bootstrap_vs_before': {}}
        variant_names = ['before', 'full', 'agree_raw', 'agree_equal_norm',
                         'conflict_raw', 'conflict_equal_norm',
                         'beta_0.5_equal_norm', 'beta_2.0_equal_norm']
        for name in variant_names:
            print('{} {}'.format(case, name), flush=True)
            model.backbone.load_state_dict(states[name]);
            qvec = extract(model, model_cfg, query, run_cfg['BATCH_SIZE'], image_format)
            gvec = extract(model, model_cfg, gallery, run_cfg['BATCH_SIZE'], image_format)
            vectors = torch.cat((qvec, gvec), dim=0)
            cache[name] = {}
            records_by_protocol = {}
            for qv, gv, label in [('Aerial', 'Aerial', 'AA'), ('Ground', 'Ground', 'GG'),
                                  ('Aerial', 'Ground', 'AG'), ('Ground', 'Aerial', 'GA')]:
                records = protocol_rows(query, qvec, gallery, gvec, qv, gv, model.device)
                records_by_protocol[label] = records
                results['protocols'].setdefault(name, {})[label] = summarize_records(records)
            same = records_by_protocol['AA'] + records_by_protocol['GG']
            cross = records_by_protocol['AG'] + records_by_protocol['GA']
            # Macro-average each direction so larger query subsets do not dominate.
            results['protocols'][name]['Same_macro'] = {
                key: float(np.mean([results['protocols'][name][p][key]['mean']
                                    for p in ('AA', 'GG')]))
                for key in ('mean_pos', 'hard_neg', 'rank1_margin', 'hard_margin', 'mean_margin', 'mAP')}
            results['protocols'][name]['Cross_macro'] = {
                key: float(np.mean([results['protocols'][name][p][key]['mean']
                                    for p in ('AG', 'GA')]))
                for key in ('mean_pos', 'hard_neg', 'rank1_margin', 'hard_margin', 'mean_margin', 'mAP')}
            all_items = items
            results['auxiliary'][name] = feature_auxiliary(all_items, vectors, probe_seed)
            cache[name] = records_by_protocol
            del qvec, gvec, vectors
        for name in variant_names[1:]:
            results['bootstrap_vs_before'][name] = {}
            for protocol in ('AA', 'GG', 'AG', 'GA'):
                results['bootstrap_vs_before'][name][protocol] = paired_bootstrap(
                    cache[name][protocol], cache['before'][protocol], draws=draws, seed=seed)
            for aggregate, protocols in [('Same_macro', ('AA', 'GG')), ('Cross_macro', ('AG', 'GA'))]:
                curr = []; before = []
                for p in protocols:
                    curr.extend(cache[name][p]); before.extend(cache['before'][p])
                results['bootstrap_vs_before'][name][aggregate] = paired_bootstrap(curr, before, draws=draws, seed=seed)
        dest = outroot / (case + '.json')
        dest.write_text(json.dumps(results, indent=2, allow_nan=False))
        all_results[case] = str(dest)
        print('Saved {}'.format(dest), flush=True)
    (outroot / 'index.json').write_text(json.dumps(all_results, indent=2))


if __name__ == '__main__':
    main()
