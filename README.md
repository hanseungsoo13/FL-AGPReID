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
