#!/usr/bin/env bash
set -u
method="$1"; round="$2"; gpu="$3"
root=logs/cargo_layer_conflict_20261221
name="${method}_base${round}"
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
printf 'running gpu=%s\n' "$gpu" > "$root/$name.status"
/root/workplace/miniconda3/envs/fastreid/bin/python -u experiments/layer_conflict_20261221/layer_intervention.py --config "experiments/view_methods_20261220/cargo_${method}_beta_base${round}_20261221.yml" --output "$root/$name" > "$root/$name.log" 2>&1
rc=$?
if [ "$rc" -eq 0 ]; then printf 'complete\n' > "$root/$name.status"; else printf 'failed exit=%s\n' "$rc" > "$root/$name.status"; fi
exit "$rc"
