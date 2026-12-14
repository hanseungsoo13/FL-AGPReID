"""DPS and DWA building blocks for the VDT FedSupWA adaptation."""
import math
import torch
import torch.nn.functional as F


def dps_mask(global_state, local_state, parameter_keys, epsilon=1e-4):
    masks = {}
    for key in parameter_keys:
        diff = (global_state[key] - local_state[key]).abs()
        lo, hi = diff.min(), diff.max()
        masks[key] = torch.ones_like(diff) if hi == lo else 1 - (diff - lo) / (hi - lo + epsilon)
    return masks


def suppress_update(global_state, local_state, masks):
    return {k: global_state[k] + masks[k] * (v - global_state[k]) if k in masks else v.clone()
            for k, v in local_state.items()}


def softmax_weights(scores):
    if not scores or not all(math.isfinite(x) for x in scores):
        raise ValueError('DWA scores must be finite and nonempty')
    values = torch.tensor(scores, dtype=torch.float64).softmax(0)
    return values.tolist()


def batch_map(features, labels):
    features = F.normalize(features.flatten(1).float(), dim=1)
    similarity = features.mm(features.t())
    same = labels.view(-1, 1).eq(labels.view(1, -1))
    aps = []
    for i in range(len(labels)):
        order = similarity[i].argsort(descending=True)
        order = order[order != i]
        matches = same[i, order].float()
        count = matches.sum()
        aps.append(((matches.cumsum(0) / torch.arange(1, len(matches) + 1, device=matches.device)) * matches).sum() / count if count else matches.new_tensor(0.))
    return torch.stack(aps).mean().item()


def update_statistics(global_state, local_states, parameter_keys):
    norms_sq = [0.0 for _ in local_states]
    dot = 0.0
    for key in parameter_keys:
        updates = [(s[key] - global_state[key]).double().flatten() for s in local_states]
        for i, u in enumerate(updates): norms_sq[i] += torch.dot(u, u).item()
        if len(updates) == 2: dot += torch.dot(updates[0], updates[1]).item()
    norms = [math.sqrt(v) for v in norms_sq]
    cosine = dot / (norms[0] * norms[1]) if len(norms) == 2 and norms[0] and norms[1] else None
    return {'norms': norms, 'cosine': cosine}


def mask_layer_means(masks):
    sums, counts = {}, {}
    for key, mask in masks.items():
        parts = key.split('.')
        layer = '.'.join(parts[:2]) if parts[0] == 'blocks' and len(parts) > 1 else parts[0]
        sums[layer] = sums.get(layer, 0.) + mask.double().sum().item()
        counts[layer] = counts.get(layer, 0) + mask.numel()
    return {key: sums[key] / counts[key] for key in sorted(sums)}


@torch.no_grad()
def batch_performance(model, batch):
    """Use the same post-training head and minibatch for both backbone scores."""
    images = (batch['images'].clone().to(model.device) - model.pixel_mean) / model.pixel_std
    camids = batch['camids'].to(model.device)
    labels = batch['targets'].to(model.device)
    global_features, view_features = model.backbone(images, camids)
    features = global_features - view_features
    neck_features = model.heads(features)
    logits = F.linear(neck_features, model.heads.weight)
    return {'accuracy': logits.argmax(1).eq(labels).float().mean().item(),
            'mAP': batch_map(features, labels)}


def dps_analysis(global_state, raw_states, masks, parameter_keys, first_round=False, suppressed_states=None):
    """Element-weighted applied-mask and update statistics, over parameters only.

    masks[0]/masks[1] and raw_states are Aerial/Ground, respectively. Empty
    masks mean the first-round identity mask. The retention ratio is
    ||suppressed update||_2 / ||raw update||_2; a zero denominator yields None.
    """
    if len(raw_states) != 2 or len(masks) != 2:
        raise ValueError('DPS analysis requires Aerial and Ground')
    groups = {'backbone': set(parameter_keys)}
    for key in parameter_keys:
        parts = key.split('.')
        if len(parts) >= 3 and parts[0] == 'blocks' and parts[1].isdigit():
            groups.setdefault('blocks.' + parts[1], set()).add(key)
    def analyze(keys):
        count = 0
        sums = [0., 0.]; squares = [0., 0.]; dot = mae = 0.
        raw_sq = [0., 0.]; suppressed_sq = [0., 0.]
        for key in sorted(keys):
            base = global_state[key].double().flatten()
            raw = [(state[key].double().flatten() - base) for state in raw_states]
            mask = [(item[key].double().flatten() if key in item else torch.ones_like(base)) for item in masks]
            count += base.numel()
            for i in range(2):
                sums[i] += mask[i].sum().item()
                squares[i] += torch.dot(mask[i], mask[i]).item()
                raw_sq[i] += torch.dot(raw[i], raw[i]).item()
                update = (suppressed_states[i][key].double().flatten() - base) if suppressed_states is not None else raw[i] * mask[i]
                suppressed_sq[i] += torch.dot(update, update).item()
            dot += torch.dot(mask[0], mask[1]).item()
            mae += (mask[0] - mask[1]).abs().sum().item()
        norms = [math.sqrt(v) for v in raw_sq]
        suppressed_norms = [math.sqrt(v) for v in suppressed_sq]
        ratios = [suppressed_norms[i] / norms[i] if norms[i] else None for i in range(2)]
        return {'parameter_count': count,
                'mask_cosine': dot / math.sqrt(squares[0] * squares[1]) if not first_round and squares[0] and squares[1] else None,
                'mask_mae': mae / count if not first_round and count else None,
                'mask_mean': dict(zip(('Aerial', 'Ground'), [v / count for v in sums])),
                'raw_update_l2': dict(zip(('Aerial', 'Ground'), norms)),
                'suppressed_update_l2': dict(zip(('Aerial', 'Ground'), suppressed_norms)),
                'update_norm_ratio': dict(zip(('Aerial', 'Ground'), ratios)),
                'suppression_fraction': dict(zip(('Aerial', 'Ground'), [1 - r if r is not None else None for r in ratios]))}
    return {'backbone': analyze(groups['backbone']),
            'blocks': {k: analyze(v) for k, v in sorted(groups.items()) if k != 'backbone'}}
