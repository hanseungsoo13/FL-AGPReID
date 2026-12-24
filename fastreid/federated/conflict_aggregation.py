"""Layerwise conflict/agree aggregation preserving legacy norm controls."""
import torch
from .update_decomposition import layer_name, split_update


def conflict_aggregate(base, states, weights, group, beta, component="conflict"):
    """Scale agreement or conflict coordinates in selected blocks, preserving norms."""
    if len(states) != 2 or len(weights) != 2:
        raise ValueError("Conflict scaling requires the two Aerial/Ground clients")
    groups = {"all": set(range(12)), "early": set(range(4))}
    if group not in groups:
        raise ValueError("CONFLICT_GROUP must be all or early")
    if component not in ("conflict", "agree"):
        raise ValueError("INTERVENTION_COMPONENT must be conflict or agree")
    total = float(sum(weights))
    wa, wb = (float(w) / total for w in weights)
    selected = {"blocks.{}".format(i) for i in groups[group]}
    update_parts = {}
    norms = {}
    for key, x in base.items():
        if not x.is_floating_point():
            if any(not torch.equal(states[0][key], state[key]) for state in states[1:]):
                raise ValueError("Non-floating buffer differs: " + key)
            update_parts[key] = None
            continue
        a = states[0][key].float() - x.float()
        b = states[1][key].float() - x.float()
        same, conflict, neutral = split_update(a, b, wa, wb)
        original = same + conflict + neutral
        selected_component = conflict if component == "conflict" else same
        amplified = original + (float(beta) - 1.0) * selected_component
        layer = layer_name(key)
        update_parts[key] = (original, amplified, layer)
        if layer in selected:
            entry = norms.setdefault(layer, [0.0, 0.0])
            entry[0] += float(original.double().square().sum())
            entry[1] += float(amplified.double().square().sum())
    scales = {}
    for layer, (before, after) in norms.items():
        if after == 0.0 and before != 0.0:
            raise ValueError("Cannot norm-match zero amplified update in " + layer)
        scales[layer] = (before / after) ** 0.5 if after else 1.0
    result = {}
    applied_norms = {}
    for key, x in base.items():
        part = update_parts[key]
        if part is None:
            result[key] = states[0][key].clone()
            continue
        original, amplified, layer = part
        if layer in selected:
            applied = amplified * scales[layer]
            applied_norms[layer] = applied_norms.get(layer, 0.0) + float(applied.double().square().sum())
        else:
            applied = original
        result[key] = (x.float() + applied).to(dtype=x.dtype)
    errors = [abs((applied_norms[layer] / before) ** 0.5 - 1.0)
              for layer, (before, _) in norms.items() if before]
    max_error = max(errors) if errors else 0.0
    return result, {"group": group, "component": component, "beta": float(beta), "scales": scales,
                    "max_relative_norm_error": max_error}
