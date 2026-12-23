#!/usr/bin/env python3
"""Train CARGO view-FedAvg with round-wise, norm-matched block conflict scaling."""
import argparse
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.cargo_update_decomposition import layer_name, split_update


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


def install_trainer(settings):
    import fastreid.federated.training as trainer
    source = Path(trainer.__file__).read_text()
    old = "global_backbone = weighted_average(backs, fedavg_weights([sizes[n] for n in clients], aggregation_weighting))"
    if source.count(old) != 1:
        raise ValueError("Unexpected FedAvg aggregation line in training.py")
    new = ("global_backbone, conflict_info = conflict_aggregate(global_backbone, backs, "
           "fedavg_weights([sizes[n] for n in clients], aggregation_weighting), "
           "s['CONFLICT_GROUP'], s['CONFLICT_BETA'], s.get('INTERVENTION_COMPONENT', 'conflict'))\n"
           "                print('ComponentFedAvg round={} group={} component={} beta={} max_norm_error={:.3g}'.format("
           "round_no + 1, conflict_info['group'], conflict_info['component'], conflict_info['beta'], "
           "conflict_info['max_relative_norm_error']), flush=True)")
    source = source.replace(old, new, 1)
    trainer.conflict_aggregate = conflict_aggregate
    exec(compile(source, trainer.__file__, "exec"), trainer.__dict__)
    trainer.train(settings)


def main():
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    settings = yaml.safe_load(Path(args.config).read_text())
    if settings.get("METHOD") != "fedavg" or settings.get("CLIENT_SPLIT") != "view":
        raise ValueError("Expected two-view FedAvg settings")
    if settings.get("ROUNDS") != 60 or settings.get("CONFLICT_BETA") != 2:
        raise ValueError("Expected a 60-round beta=2 experiment")
    install_trainer(settings)


if __name__ == "__main__":
    main()
