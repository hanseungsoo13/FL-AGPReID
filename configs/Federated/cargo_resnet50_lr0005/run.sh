#!/bin/bash
# Usage: run.sh GPU METHOD   METHOD: centralized, fedavg, prototype, fedrcl, prototype_ce, shared_prototype_ce
# Trains, then evaluates rounds 150 and 300. Stops at the first failure.
set -euo pipefail
gpu=$1; method=$2
here=$(cd "$(dirname "$0")" && pwd); cd "$here/../../.."
env=/root/workplace/miniconda3/envs/fastreid
[ -f "$here/$method.yml" ] || { echo "Unknown method: $method"; exit 1; }
output=$(sed -n 's/^OUTPUT: //p' "$here/$method.yml")
[ ! -e "$output" ] || { echo "Output exists: $output"; exit 1; }
used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
[ "$used" -lt 500 ] || { echo "GPU $gpu is in use: $used MiB"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu LD_PRELOAD=$env/lib/libstdc++.so.6 PYTHONDONTWRITEBYTECODE=1
{ echo "START $method host=$(hostname) gpu=$gpu commit=$(git rev-parse HEAD) $(date -Is)"
  "$env/bin/python" -u tools/train_fl.py --config-file "$here/$method.yml"
  for round in 0150 0300; do "$env/bin/python" -u tools/eval_federated.py --config-file "$here/eval_${method}_$round.yml"; done
  echo "DONE $method $(date -Is)"; } 2>&1 | tee "logs/train_$(basename "$output").log"
