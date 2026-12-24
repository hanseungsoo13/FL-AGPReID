"""Sample-weighted averaging for model backbone state dictionaries."""
import torch


def weighted_average(states, weights):
    if not states or len(states) != len(weights) or any(w <= 0 for w in weights):
        raise ValueError('Expected nonempty states and positive sample weights')
    keys = states[0].keys()
    if any(s.keys() != keys for s in states):
        raise ValueError('Backbone states must have identical keys')
    result = {}
    total = float(sum(weights))
    for key in keys:
        tensors = [state[key].detach().cpu() for state in states]
        if tensors[0].is_floating_point():
            result[key] = sum(t.float() * (w / total) for t, w in zip(tensors, weights))
        else:
            if any(not torch.equal(tensors[0], t) for t in tensors[1:]):
                raise ValueError('Non-floating buffer differs: {}'.format(key))
            result[key] = tensors[0].clone()
    return result


def fedavg_weights(sizes, weighting='samples'):
    """Return unnormalized FedAvg weights; equal gives every client one vote."""
    if weighting == 'samples':
        return list(sizes)
    if weighting == 'equal':
        return [1.0] * len(sizes)
    raise ValueError('AGGREGATION_WEIGHTING must be samples or equal')


def weighted_average_first_buffer(states, weights):
    total = sum(weights)
    if total <= 0:
        raise ValueError('Aggregation weights must sum to a positive value')
    result = {}
    for key in states[0]:
        values = [s[key] for s in states]
        if values[0].is_floating_point():
            result[key] = sum(v * (w / total) for v, w in zip(values, weights))
        else:
            result[key] = values[0].clone()
    return result
