#!/bin/bash
set -u
kind="$1"
gpu="$2"
dir=experiments/fedproto_camera_20261229
export CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$PWD"
/root/workplace/miniconda3/envs/fastreid/bin/python -u "$dir/train_fedproto.py" "$kind" > "$dir/$kind.log" 2>&1
status=$?
printf '%s\n' "$status" > "$dir/$kind.exit"
