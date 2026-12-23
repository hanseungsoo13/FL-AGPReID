#!/bin/bash
set -u
cd /root/workplace/project/FL-AGReID/analysis-federated || exit 1
base=experiments/cross_model_norm_matched_20261223
out="$base/cargo_cross_model_norm_matched_alpha1_seed42_60rounds_output"
status="$base/evaluation_status.txt"
printf 'waiting for training (PID 92288)\n' > "$status"
while ps -p 92288 -o args= 2>/dev/null | grep -q '[t]rain_norm_matched.py'; do sleep 300; done
if [ ! -s "$out/round_60.pth" ]; then printf 'training ended without round_60.pth; inspect training log\n' > "$status"; exit 1; fi
export CUDA_VISIBLE_DEVICES=9 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
for round in 20 40 60; do
  printf 'evaluating round %s on GPU 9\n' "$round" > "$status"
  /root/workplace/miniconda3/envs/fastreid/bin/python -u tools/eval_camera_fl_fast.py --checkpoint "$out/round_${round}.pth" --output "$base/cargo_cross_model_norm_matched_alpha1_round${round}_eval.json" --batch-size 64 > "$base/cargo_cross_model_norm_matched_alpha1_round${round}_eval.log" 2>&1 || { printf 'evaluation failed at round %s; inspect evaluation log\n' "$round" > "$status"; exit 1; }
done
printf 'evaluation complete: rounds 20, 40, 60\n' > "$status"
