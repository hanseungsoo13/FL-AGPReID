# ResNet-50 comparison experiments

Eight settings cover centralized, MOON, local prototype contrast and FedRCL for
AG-ReIDv2 and CARGO. AG-ReIDv2 uses camera clients; CARGO uses Aerial/Ground
view clients. Centralized merges the same training data and uses a single shared
classifier. All configurations use the torchvision ResNet-50 + 512-dimensional
bottleneck and ImageNet weights from the existing ResNet FedAvg experiment.

Each run uses 300 communication rounds (300 epochs for centralized), one local
epoch, batch size 32, four instances per identity, CE + batch-hard triplet,
SGD with momentum 0.9, weight decay 0.0005 and Nesterov enabled. The base learning
rate is 0.05; the ResNet backbone uses 0.005 as in the existing ResNet FedAvg
runner. The optimizer is initialized at each federated local round. Centralized runs
retain SGD momentum across epochs and save optimizer state for exact resume; old
centralized checkpoints without it remain available for evaluation only. No
learning-rate scheduler is configured. Checkpoints are saved at 150 and 300. Every configuration has a distinct output path. If it already exists, a
repeat uses a new `__run02` directory; the actual path is printed.

The auxiliary loss weight is 1.0. MOON uses temperature 0.5 and frozen previous
local/global encoders from the second round onwards. Prototype uses temperature
0.1 and an ID bank extracted from each client's own images with the round-start
global encoder. These are the repository's existing local-ID and embedding-level
variants, not claims of unmodified official implementations. FedRCL uses
temperature 0.05, threshold 0.7 and beta 1.0. Because ViT block tokens do not
exist in ResNet, it applies the existing relaxed contrastive loss to spatially
averaged features from ResNet `layer1`–`layer4` and averages the four losses.
That is an explicit ResNet adaptation of the previous experiment.

Run one configuration from the repository root (set the visible GPU as needed):

```bash
CUDA_VISIBLE_DEVICES=2 python -u tools/train_fl.py \
  --config-file configs/Federated/resnet50_methods/agreidv2_moon.yml
```

`DEVICE: cuda:0` in the YAML refers to the first visible GPU. Change dataset and
method in the config filename to select any of the eight runs. The training
manifest and round logs include the selected method and auxiliary loss. These
configuration files do not start a run by themselves.

Evaluate a saved checkpoint using `tools/eval_federated.py`; see
[the common evaluation instructions](../../../docs/federated_training.md).
The evaluator reports ALL, AA/GG/AG/GA and camera-pair metrics where valid
queries exist.

For example, create an evaluation YAML with:

```yaml
CHECKPOINT: logs/agreidv2_camera_moon_300_seed42/round_0300.pth
OUTPUT: logs/agreidv2_camera_moon_300_seed42/eval_0300.json
DEVICE: cuda:0
BATCH_SIZE: 64
WORKERS: 4
```

Then run `CUDA_VISIBLE_DEVICES=2 python -u tools/eval_federated.py --config-file eval.yml`.
