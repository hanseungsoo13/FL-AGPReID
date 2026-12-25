# CARGO ResNet-50 camera experiments

Use the common centralized model once for both view and camera comparisons.
The centralized config combines the Aerial/Ground data and uses one identity
classifier; the four federated configs partition the same training records by
all 13 cameras. All use seed 42, 300 rounds (centralized: 300 epochs), one
local epoch, batch size 32, CE + batch-hard triplet, base LR 0.05 (backbone
0.005), SGD momentum 0.9 and weight decay 0.0005. No LR scheduler is configured.
The centralized optimizer retains momentum across epochs; federated optimizers
reset each local round. Checkpoints are saved at rounds 150 and 300.

These match the previous CARGO view-based method configurations' base LR. The
older CARGO camera/view FedAvg used base LR 0.005, so its results are not a
controlled comparison for these configs. The new camera FedAvg provides the
matched reference. Auxiliary loss weights and temperatures follow the existing
ResNet view-based implementations; FedRCL uses ResNet layer1-4 features.

From the repository root, select a free GPU and a configuration, for example:

```bash
CUDA_VISIBLE_DEVICES=0 /root/workplace/miniconda3/envs/fastreid/bin/python -u \
  tools/train_fl.py --config-file configs/Federated/cargo_resnet50_camera/moon.yml
```

Substitute `centralized`, `fedavg`, `moon`, `prototype`, or `fedrcl`. Dataset
and pretrained-weight paths must exist on the execution host. Output paths are
in each YAML; a pre-existing output directory causes an automatically suffixed
new run directory. Use the actual printed directory when preparing an evaluation
YAML for `tools/eval_federated.py`; see `docs/federated_training.md`. Evaluate
rounds 150 and 300 with the common ALL, AA, GG, AG, GA and camera-pair protocol.

Evaluation YAMLs are supplied for every method and round, for example:

```bash
CUDA_VISIBLE_DEVICES=0 /root/workplace/miniconda3/envs/fastreid/bin/python -u \
  tools/eval_federated.py --config-file \
  configs/Federated/cargo_resnet50_camera/evaluation/moon_round0300.yml
```

If training creates a suffixed output directory, update `CHECKPOINT` and
`OUTPUT` in the evaluation YAML to that actual directory before evaluating.
