#!/bin/bash
set -u
cd /root/workplace/project/FL-AGReID/analysis-federated || exit 1
export CUDA_VISIBLE_DEVICES=9 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
base=experiments/fixed_checkpoint_perturbation_20261223
ck=experiments/cross_model_feature_20261222/cargo_cross_model_feature_alpha1_seed42_60rounds_output
for round in 20 40 60; do
 printf 'analyzing round %s\n' "$round" > "$base/status.txt"
 /root/workplace/miniconda3/envs/fastreid/bin/python -u "$base/analyze.py" --checkpoint "$ck/round_${round}.pth" --output "$base/round_${round}.json" --gradient-batches 4 > "$base/round_${round}.log" 2>&1 || { printf 'failed round %s; inspect log\n' "$round" > "$base/status.txt"; exit 1; }
done
printf 'complete\n' > "$base/status.txt"
