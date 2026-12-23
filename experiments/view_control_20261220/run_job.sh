#!/usr/bin/env bash
set -u
job="$1"; gpu="$2"; kind="$3"; evaluator="$4"
base=experiments/view_control_20261220
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
py=/root/workplace/miniconda3/envs/fastreid/bin/python
status="$base/${job}.status"
log="$base/${job}.log"
printf 'training\n' > "$status"
"$py" -u "$base/train_controlled.py" --config "$base/${job}.yml" --kind "$kind" > "$log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then printf 'training_failed exit=%s\n' "$rc" > "$status"; exit "$rc"; fi
printf 'evaluating\n' > "$status"
checkpoint="$base/${job}_output/round_20.pth"
if [ "$evaluator" = vdt ]; then
  "$py" -u tools/eval_fl.py --checkpoint "$checkpoint" --models global --split test --batch-size 64 --output "$base/${job}_round20.json" >> "$log" 2>&1
else
  "$py" -u tools/eval_camera_fl_fast.py --checkpoint "$checkpoint" --output "$base/${job}_round20.json" --batch-size 64 >> "$log" 2>&1
fi
rc=$?
if [ "$rc" -ne 0 ]; then printf 'evaluation_failed exit=%s\n' "$rc" > "$status"; exit "$rc"; fi
printf 'complete\n' > "$status"
