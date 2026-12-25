# Federated training and evaluation

## Entry points

Run training with the YAML settings used by the selected backend:

```bash
python tools/train_fl.py --config-file configs/Federated/agreidv2_resnet50_camera_triplet_fedavg.yml
```

Set `BACKEND: fastreid` (the default) for the existing FastReID/VDT training
configuration, or `BACKEND: torchvision_resnet50` for the legacy torchvision
ResNet-50 encoder with its 512-dimensional bottleneck. These are distinct model
architectures and checkpoint formats; do not interchange their weights. The
ResNet example configurations cover camera FedAvg, view FedAvg, and camera MEDA.
Paths, device, output directory, and training duration are YAML settings. If an
output directory already exists, training creates a new directory with a suffix
such as `__run02` and prints the actual path. Existing runs are preserved; a
resume from an existing output also writes to a newly allocated directory.

Evaluate either supported checkpoint format with:

```yaml
# eval.yml
CHECKPOINT: /path/to/round_checkpoint.pth
OUTPUT: /path/to/evaluation.json
DEVICE: cuda:0
BATCH_SIZE: 64
WORKERS: 4
```

```bash
python tools/eval_federated.py --config-file eval.yml
```

When an evaluation JSON already exists, the evaluator writes a suffixed file
such as `eval__run02.json` and prints its path.

The model-specific feature extraction paths are retained; retrieval reports ALL,
AA/GG/AG/GA and camera-pair metrics where the dataset permits them. An empty
protocol has no valid result. Existing experiment entry points remain available
for historical configurations.

## Supported combinations

* The FastReID backend retains the existing CARGO, AG-ReID v2 and CP2108
  camera/view partitions and model construction through `VDT_CONFIG`. FedAvg
  supports baseline, MOON, local-ID prototype and FedRCL objectives. Dual
  prototype requires view clients. FedSupWA, local training, partial aggregation,
  conflict aggregation, SAM variants, and historical perturbation experiments
  retain their existing restrictions. The CLI rejects unsupported combinations.
* The torchvision backend supports centralized training, camera/view splits, FedAvg and MEDA,
  plus MOON, local prototype and stage-based FedRCL variants with CE and legacy
  triplet loss and identity sampling. See the [eight experiment settings](../configs/Federated/resnet50_methods/README.md). MEDA is the existing
  local adapter's implementation, including its warmup and covariance weighting;
  it is not a claim of an independently verified official reproduction.
* These profiles are not a promise that every dataset, backbone, objective and
  aggregation combination can be composed. Check the validation error and
  existing experiment configuration for a supported combination.

The trainers print a `TRAINING_MANIFEST` describing the selected objective,
optimizer, partition and aggregation settings. The existing FastReID models,
backbones, forward methods and loss implementations are not changed.

## Checkpoints and reproducibility

FastReID and torchvision checkpoints retain their respective parameter names and
model-specific loading. ResNet checkpoints produced by the refactored runner
include RNG state for exact continuation. An older checkpoint can only be resumed
exactly when it contains the required RNG state and compatible settings; the
runner rejects missing state instead of silently starting a different run. Older
FastReID checkpoints can be loaded using the legacy resume behavior, but do not
include all random/sampler state and cannot guarantee bitwise continuation.

Existing output and checkpoint files are not migrated or overwritten. Tests use
small CPU fixtures; the historical parity tests need the base Git commit and,
for the legacy MEDA adapter comparisons, the local adapter and ImageNet weights.

## Refactor audit and verification

* Round/client traversal is shared by the FastReID and torchvision profiles;
  optimizer and forward/loss paths stay profile-specific. Their BatchNorm buffer
  aggregation policies remain distinct for checkpoint and behavior compatibility.
* Historical experiment wrappers call explicit functions instead of modifying
  source strings or patching trainer functions. Existing checkpoint/result files
  and the separate MEDA source directory are not altered.
* Small deterministic fixtures compare the prior and current FastReID paths for
  camera/view objectives, FedSupWA, partial/conflict aggregation, SAM, and the
  migrated perturbation wrappers. Dataset partition, optimizer scheduling,
  checkpoint schemas and protocol metrics have separate regression tests.
* A two-round CPU test using actual torchvision ResNet-50 compares the previous
  local MEDA adapter and the shared entry point for both MEDA and its all-warmup
  FedAvg configuration. It checks model parameters, heads, RNG, resume and
  evaluation results. The historical all-warmup checkpoint's unused covariance
  is not retained when resumed as FedAvg; it does not affect its updates.
* These checks do not establish bitwise reproducibility of GPU training, the
  accuracy of every possible configuration, or full real-data VDT training
  equivalence. Long training and existing experiment outputs were not rerun.
