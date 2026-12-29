#!/bin/bash
set -u
name="$1"
folder="$2"
gpu="$3"
dir=experiments/prototype_bank_ablation_20261228
while [ ! -f "$dir/$name.exit" ]; do
  now=$(date +%s)
  if [ -f "$dir/$name.log" ]; then
    modified=$(stat -c %Y "$dir/$name.log")
    if [ $((now-modified)) -gt 5400 ]; then printf '%s STALLED log unchanged >90min\n' "$(date -Is)" >> "$dir/$name.monitor.log"; fi
  fi
  printf '%s RUNNING\n' "$(date -Is)" >> "$dir/$name.monitor.log"
  sleep 300
done
status=$(cat "$dir/$name.exit")
printf '%s TRAIN_EXIT %s\n' "$(date -Is)" "$status" >> "$dir/$name.monitor.log"
if [ "$status" != 0 ]; then exit 1; fi
if [ ! -f "$dir/$folder/round_0300.pth" ]; then printf '%s CHECKPOINT_MISSING\n' "$(date -Is)" >> "$dir/$name.monitor.log"; exit 2; fi
CUDA_VISIBLE_DEVICES="$gpu" /root/workplace/miniconda3/envs/fastreid/bin/python -u tools/eval_federated.py --config-file "$dir/${name}_eval.yml" > "$dir/${name}_eval.log" 2>&1
status=$?
printf '%s\n' "$status" > "$dir/${name}_eval.exit"
printf '%s EVAL_EXIT %s\n' "$(date -Is)" "$status" >> "$dir/$name.monitor.log"
