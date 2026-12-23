#!/usr/bin/env bash
set -u
group="$1"
gpu="$2"
component="${3:-conflict}"
root="logs/cargo_layer_conflict_20261221"
if [ "$component" = "conflict" ]; then
  name="full_${group}"
  config="experiments/view_methods_20261220/cargo_fedavg_${group}_block_beta2_60rounds_20261221.yml"
else
  name="full_${component}_${group}"
  config="experiments/view_methods_20261220/cargo_fedavg_${group}_${component}_block_beta2_60rounds_20261221.yml"
fi
mkdir -p "$root"
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
printf 'running gpu=%s group=%s beta=2 rounds=60\n' "$gpu" "$group" > "$root/$name.status"
/root/workplace/miniconda3/envs/fastreid/bin/python -u experiments/layer_conflict_20261221/train_layer_conflict.py --config "$config" > "$root/$name.log" 2>&1
rc=$?
if [ "$rc" -eq 0 ]; then printf 'complete\n' > "$root/$name.status"; else printf 'failed exit=%s\n' "$rc" > "$root/$name.status"; fi
exit "$rc"
