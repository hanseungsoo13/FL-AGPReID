#!/bin/bash
set -u
name="$1"
kind="$2"
gpu="$3"
dir=experiments/prototype_bank_ablation_20261228
export CUDA_VISIBLE_DEVICES="$gpu" BANK_EXPERIMENT="$kind" PYTHONPATH="$PWD"
/root/workplace/miniconda3/envs/fastreid/bin/python -u -c 'import importlib.util,sys,yaml; p=sys.argv[1]; spec=importlib.util.spec_from_file_location("banktrain",p+"/train_ablation.py"); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); m.train(yaml.safe_load(open(p+"/"+sys.argv[2]+".yml")))' "$dir" "$name" > "$dir/$name.log" 2>&1
status=$?
printf '%s\n' "$status" > "$dir/$name.exit"
exit "$status"
