# Federated Aerial–Ground Person ReID with VDT

## Environment and dataset

The experiments use Python 3.7, PyTorch 1.8.1, torchvision 0.9.1, and CUDA 11.1. For example:

```bash
conda create -n fastreid python=3.7 -y
conda activate fastreid
conda install pytorch=1.8.1 torchvision=0.9.1 cudatoolkit=11.1 mkl=2021.4 intel-openmp=2021.4 -c pytorch -c conda-forge
pip install yacs termcolor tabulate tensorboard scikit-learn easydict prettytable opencv-python matplotlib scipy Pillow pyyaml gdown
```

The MKL and Intel OpenMP versions prevent a PyTorch 1.8.1 `iJIT_NotifyEvent` import error observed with MKL 2025.

Download the [CARGO dataset](https://drive.google.com/file/d/1yDjyH0VtW7efxP3vgQjIqTx2oafCB67t/view?usp=drive_link) and arrange the official splits as follows:

```text
~/dataset/ReID/CARGO/
  train/Cam1/...jpg ... Cam13/...jpg
  query/Cam1/...jpg ... Cam13/...jpg
  gallery/Cam1/...jpg ... Cam13/...jpg
```

Cameras 1–5 form the Aerial client and cameras 6–13 form the Ground client. Set `DATA_ROOT` in each training YAML if the dataset is elsewhere. Place the ViT-Base/16 ImageNet pretrained weights `jx_vit_base_p16_224-80ecf9dd.pth` in the repository root, or set `PRETRAIN` in each training YAML to its path. Run all commands below from the repository root.

The supplied YAML files use the full official training split, seed 42, batch size 64, 20 rounds, one local epoch per round, and 10 FT epochs. `DEVICE: cuda:0` addresses the GPU exposed by `CUDA_VISIBLE_DEVICES`. Existing output directories are never overwritten: before rerunning, change `OUTPUT` in the training YAML and change both `SOURCE` and `OUTPUT` in its FT YAML accordingly. Evaluation also refuses to overwrite an existing output file.

## Training

Choose a GPU by changing `CUDA_VISIBLE_DEVICES`; train the methods needed for Tables 1–3:

```bash
# Independent
CUDA_VISIBLE_DEVICES=0 python tools/train_fl.py --config-file configs/Federated/cargo_full_local_seed42_20261210.yml

# FedAvg (sample-count weights)
CUDA_VISIBLE_DEVICES=0 python tools/train_fl.py --config-file configs/Federated/cargo_full_fedavg_seed42_20261210.yml

# FedAvg Equal
CUDA_VISIBLE_DEVICES=0 python tools/train_fl.py --config-file configs/Federated/cargo_full_fedavg_equal_seed42.yml

# FedAvg + DPS
CUDA_VISIBLE_DEVICES=0 python tools/train_fl.py --config-file configs/Federated/cargo_full_fedavg_dps_seed42.yml

# FedAvg + DWA
CUDA_VISIBLE_DEVICES=0 python tools/train_fl.py --config-file configs/Federated/cargo_full_fedavg_dwa_seed42.yml

# FedAvg + DPS + DWA
CUDA_VISIBLE_DEVICES=0 python tools/train_fl.py --config-file configs/Federated/cargo_full_fedsupwa_seed42.yml
```

DPS and DWA are adaptations of FedSupWA to the existing VDT/FedAvg training loop. The server aggregates backbones; client-specific classifier heads remain local.

## Fine-tuning

Run the corresponding training command first. Each FT YAML loads its `SOURCE` checkpoint and writes a new checkpoint to `OUTPUT`.

```bash
# Independent + FT
CUDA_VISIBLE_DEVICES=0 python tools/personalize_fl.py --config-file configs/Federated/cargo_full_local_ft_seed42_20261210.yml

# FedAvg + FT
CUDA_VISIBLE_DEVICES=0 python tools/personalize_fl.py --config-file configs/Federated/cargo_full_fedavg_ft_seed42_20261210.yml

# FedAvg Equal + FT
CUDA_VISIBLE_DEVICES=0 python tools/personalize_fl.py --config-file configs/Federated/cargo_full_fedavg_equal_ft_seed42.yml

# FedAvg + DWA + FT
CUDA_VISIBLE_DEVICES=0 python tools/personalize_fl.py --config-file configs/Federated/cargo_full_fedavg_dwa_ft_seed42.yml
```

## Evaluation

Evaluate the official test split using `global` for federated models before FT and `local` for Independent or personalized models. Set the checkpoint to the `OUTPUT` directory of the corresponding YAML. For example:

```bash
mkdir -p results
CUDA_VISIBLE_DEVICES=0 python tools/eval_fl.py --checkpoint logs/cargo_full_fedavg_seed42_20261210/checkpoint.pth --models global --split test --output results/fedavg.json
CUDA_VISIBLE_DEVICES=0 python tools/eval_fl.py --checkpoint logs/cargo_full_fedavg_ft_seed42_20261210/checkpoint.pth --models local --split test --output results/fedavg_ft.json
```

The output JSON contains AA, GG, AG, and GA mAP, rank-1/5/10, and valid-query counts. Same-view mAP is the arithmetic mean of AA and GG; cross-view mAP is the mean of AG and GA. For `local`, each image uses its view-specific client model. Same-camera matches of the same ID and identical images are excluded, and queries without a valid match are omitted.

| Method | Checkpoint directory under `logs/` | `--models` |
|---|---|---|
| Independent | `cargo_full_local_seed42_20261210` | `local` |
| Independent + FT | `cargo_full_local_ft_seed42_20261210` | `local` |
| FedAvg | `cargo_full_fedavg_seed42_20261210` | `global` |
| FedAvg + FT | `cargo_full_fedavg_ft_seed42_20261210` | `local` |
| FedAvg Equal | `cargo_full_fedavg_equal_seed42` | `global` |
| FedAvg Equal + FT | `cargo_full_fedavg_equal_ft_seed42` | `local` |
| FedAvg + DPS | `cargo_full_fedavg_dps_seed42` | `global` |
| FedAvg + DWA | `cargo_full_fedavg_dwa_seed42` | `global` |
| FedAvg + DWA + FT | `cargo_full_fedavg_dwa_ft_seed42` | `local` |
| FedAvg + DPS + DWA | `cargo_full_fedsupwa_seed42` | `global` |

Replace the checkpoint directory and output filename in the example to evaluate each method. For training, `tools/train_fl.py` uses `fastreid/federated/training.py`; FT and evaluation use `tools/personalize_fl.py` and `tools/eval_fl.py`. The underlying VDT and FastReID implementation is retained.

### Camera-client ViT FedAvg

`CLIENT_SPLIT: camera` creates one client per CARGO camera present in the official train split. ViT is shared by sample-weighted FedAvg; each client's ID classifier stays local. Set `DATA_ROOT`, `PRETRAIN`, and `OUTPUT` in the YAML for your environment. This is a standard ViT experiment, not VDT, and uses the official query/gallery with same-camera positives excluded.

```bash
CUDA_VISIBLE_DEVICES=6 python tools/train_fl.py --config-file configs/Federated/cargo_camera_vit_fedavg_seed42.yml
CUDA_VISIBLE_DEVICES=6 python tools/eval_camera_fl.py --checkpoint logs/cargo_camera_vit_fedavg_60rounds_seed42/checkpoint.pth --output logs/cargo_camera_vit_fedavg_60rounds_seed42/test.json
```

The output contains overall retrieval metrics and directional query-to-gallery camera-pair metrics. The batch size is 64 with 4 images per identity; each client needs at least 16 training identities and 64 images. `ROUNDS: 60`, `LOCAL_EPOCHS: 1` and seed 42 are defaults, not matched to the earlier two-client run's update count.

### AG-ReID v2 camera-client ViT FedAvg

AG-ReID v2 uses C0, C2 and C3 as camera clients. Its training loader removes identities present in query/gallery. The experiment uses 60 rounds, one local epoch per round and batch size 64; backbone aggregation is sample-weighted. The shared ViT backbone is evaluated on official query/gallery with same-camera positives excluded.

```bash
CUDA_VISIBLE_DEVICES=6 python tools/train_fl.py --config-file configs/Federated/agreidv2_camera_vit_fedavg_60rounds_seed42.yml
CUDA_VISIBLE_DEVICES=6 python tools/eval_camera_fl.py --checkpoint logs/agreidv2_camera_vit_fedavg_60rounds_seed42/checkpoint.pth --output logs/agreidv2_camera_vit_fedavg_60rounds_seed42/test.json
```

To evaluate the exact AG-ReID v2 protocol list (rather than all camera images),
use `--protocol exp1` (C0→C3), `exp2` (C0→C2), `exp4` (C3→C0), or
`exp5` (C2→C0). For example:

```bash
CUDA_VISIBLE_DEVICES=6 python tools/eval_camera_fl.py --checkpoint logs/agreidv2_camera_vit_fedavg_60rounds_seed42/checkpoint.pth --protocol exp1 --output logs/agreidv2_camera_vit_fedavg_60rounds_seed42/exp1.json
```

The experiment list files must be alongside the `AG-ReID.v2` directory. The
existing evaluator's same-camera and duplicate-image filtering still applies;
match the published protocol's metric details before comparing results.

### AG-ReID v2 camera-client ResNet-50 FedAvg

The ResNet-50 experiment uses the existing camera split and retrieval metrics,
with ImageNet-pretrained ResNet-50 and a 512-dimensional bottleneck. Each
client retains its classifier; the encoder is aggregated by training-set size.
This experiment uses cross-entropy only and does not use MEDA augmentation.
Set `DATA_ROOT`, `PRETRAIN`, and `OUTPUT` in the training YAML before running.
The output directory must not already exist.

```bash
python -u experiments/agreidv2_resnet50_fedavg_20261223/train_fedavg.py --config experiments/agreidv2_resnet50_fedavg_20261223/train.yml
python -u tools/eval_resnet50_fedavg.py --config experiments/agreidv2_resnet50_fedavg_20261223/eval300.yml
```

The evaluation uses the same camera and view retrieval protocol as
`tools/eval_camera_fl_fast.py`. Checkpoint paths are set in the evaluation YAML.

## Federated training and evaluation

See [Federated training and evaluation](docs/federated_training.md) for the shared CLI, supported configurations, and checkpoint compatibility.
