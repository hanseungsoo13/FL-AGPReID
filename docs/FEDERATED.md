# Federated VDT experiments

Run from the repository root in the existing `fastreid` environment. Settings live in YAML; copy a config and choose a new `OUTPUT` for every run. No output directory is overwritten. Clients run sequentially on the configured device; this is a simulation, not networked FL.

- `configs/Federated/agreidv2.yml`: AG-ReID.v2. `DATA_ROOT` points directly to the directory containing `train_all`, `query`, and `gallery`.
- `configs/Federated/cargo.yml`: CARGO. `DATA_ROOT` must contain complete `train`, `query`, and `gallery` directories with `Cam1` ... `Cam13` folders.
- `METHOD` is `fedavg` or `local`. To use every official training identity, set `TOY_IDS: null` and `VAL_FRACTION: 0`. To retain an ID-level validation split, set `TOY_IDS: null` and keep a positive validation fraction. Otherwise the toy sample is selected deterministically before the ID-level train/validation split. `ROUNDS`, `LOCAL_EPOCHS`, `BATCH_SIZE`, `LR`, `SEED`, `DEVICE`, and other settings are in the YAML.
- Set `PRETRAIN` to the ImageNet ViT checkpoint. The program stops if it is missing. The output checkpoint records the settings, IDs, local heads, and global backbone.

```bash
conda activate fastreid
python tools/train_fl.py --config-file configs/Federated/agreidv2.yml
```

For the independent baseline, copy the YAML, change `METHOD` to `local` and `OUTPUT` to a different location, and run the same command. Both methods perform the same number of updates per client and reset their optimizers each round. FedAvg averages only the backbone using sample counts; client heads remain local. Both use the original VDT identity losses, sampler, transforms, optimizer, clipping and AMP; view losses are disabled. Learning rate uses a continuous warmup/cosine schedule across rounds. The checkpoint is written after every completed round; automatic resume is not implemented.

To personalize either baseline, copy `configs/Federated/personalize.yml`, set `SOURCE` to its checkpoint and `OUTPUT` to a new directory, then run:

```bash
python tools/personalize_fl.py --config-file configs/Federated/personalize.yml
```

This performs full-backbone local fine-tuning without further aggregation. Use identical settings for independent and FedAvg comparisons. Partial and feature-alignment personalization are not implemented.

Evaluate validation before final test. Use `--models global` for a FedAvg global backbone, or `--models local` for independent/personalized client backbones. Global evaluation extracts pre-BN, L2-normalized VDT features with the common backbone; local cross-view evaluation uses the respective client model on each side.

```bash
python tools/eval_fl.py --checkpoint logs/federated_agreidv2/checkpoint.pth --models global --split validation --output validation.json
python tools/eval_fl.py --checkpoint logs/personalized_agreidv2/checkpoint.pth --models local --split test --output test.json
```

Validation partitions the held-out training IDs by alternating sorted images within each ID/camera group; it is not the official test protocol. Final evaluation uses the dataset's query and gallery. Identical filenames are always removed from retrieval. By default same-ID same-camera gallery images are also removed; `--allow-same-camera` retains them. Reports include valid/invalid query counts, Rank-1/5/10, mAP and mINP, and use `null` when no valid queries remain. On AG-ReID.v2, Aerial has only camera C0, so AA has no valid queries under the default same-camera rule. Report any alternate rule alongside results.

AG-ReID.v2's supplied `train_all` shares 195 person IDs with its query/gallery. This implementation removes all test IDs from training before the train/validation split (32,908 images and 395 IDs in the inspected dataset). This is an explicit ID-disjoint protocol, not a claim that `train_all` is an official ID-disjoint split. C0 is Aerial, C2 wearable and C3 CCTV, as indicated by the supplied cross-view lists. These choices affect comparability with other protocols.

## Ditto experiments

`tools/personalize_fl.py` also supports a nonnegative `LAMBDA`: it adds `(LAMBDA / 2) * sum((personal - global)^2)` over **backbone parameters only**. The global reference is frozen at the beginning of fine-tuning; heads and BNNeck are local and unregularized. `LAMBDA: 0` follows the original fine-tuning path. The loss, weighted penalty and separate gradient norms are printed once per epoch.

The toy configurations `configs/Federated/cargo_toy_ditto_ft_lambda_*.yml` reuse the existing toy FedAvg checkpoint and its held-out training IDs. Evaluate each output with `tools/eval_fl.py --models local --split validation` and pick lambda on validation. These toy checkpoints cannot be used as full-training results; after selecting lambda, adapt the FT YAML to the full FedAvg checkpoint and use a fresh output directory. Do not choose lambda from the official test results.

`configs/Federated/cargo_toy_ditto_joint.yml` sets `METHOD: ditto`, `DITTO_LAMBDA`, `PERSONAL_EPOCHS`, and `PERSONAL_LR` for joint training using `tools/train_fl.py`. Each round's global branch follows the existing FedAvg training; personalized backbones and local heads persist across rounds with separate persistent optimizers and are pulled toward the round-start global backbone. Fractional per-round budgets are distributed as integer steps so the total is exactly `PERSONAL_EPOCHS` epochs. The personal sampler uses a private NumPy stream. Exact global-branch reproducibility is not guaranteed: the existing asynchronous FastReID loader can consume shared random state concurrently; repeated CPU smoke runs of ordinary FedAvg with the same seed already produced different losses. Compare runs statistically and do not assume that a joint run will reproduce an older FedAvg checkpoint bit-for-bit. The checkpoint's `clients` are personalized models and `global_clients` are the global-update client states; use `--models local` to evaluate the personalized pair or `--models global` to evaluate the shared backbone. This is an adaptation of Ditto to local ReID heads, not the authors' original full-model regularization.

Joint training must be run afresh: old FedAvg outputs preserve only the last round, not all round-start references. Existing evaluation supports the checkpoints, but drift analysis and automatic resume are not implemented. Configured output directories must be changed for each run. Personal optimizer momentum persists across rounds; the existing global branch resets its optimizer each round.

Full CARGO matched-budget Joint configurations `cargo_full_ditto_joint_matched_lambda_*_seed42.yml` use the same 20 local epochs, 0.008 base learning rate, warmup/cosine schedule, and per-round optimizer/AMP scaler reset for both branches. `PERSONAL_RESET_OPTIMIZER: true` only resets the personal optimizer and scaler; the personal model parameters and local head persist across rounds. Original Joint configurations keep the personal optimizer across rounds by default. Equal update budgets do not make Joint equivalent to post-FedAvg FT: their initial states and training times differ.

### FedSupWA-inspired DPS + DWA adaptation

`METHOD: fedsupwa` reuses the FedAvg training loop and client-specific heads.
It is an adaptation, not a full reproduction of FedSupWA: memory classifier,
style augmentation, additional local model and test-guided memory updates are
not included. First-round DPS is identity; after aggregation, per-client masks
are computed from the absolute global/local difference, independently within
each floating backbone parameter tensor. The previous round's mask is applied
to the current local backbone update after training. Non-parameter buffers and
client heads are not masked. DWA computes the softmax of the change in batch
mAP plus classification accuracy on the last local training minibatch. Both
measurements use that same augmented batch, the same post-training local head,
and evaluation mode; mAP uses normalized pre-neck VDT features, excludes the
query itself and assigns AP zero for queries without batch positives. These
choices differ from the original code and do not use the official test split.

Configurations: `cargo_toy_fedsupwa_seed42.yml` and
`cargo_full_fedsupwa_seed42.yml`. `DPS_ENABLED` and `DWA_ENABLED` can be
independently disabled for ablations; with DWA disabled, aggregation uses sample
counts. Set a distinct `OUTPUT` for each run; existing outputs are protected.
Run `CUDA_VISIBLE_DEVICES=7 python tools/train_fl.py --config-file
configs/Federated/cargo_full_fedsupwa_seed42.yml`, then evaluate its global
checkpoint with `tools/eval_fl.py --models global --split test`. The full
configuration uses all official training IDs and has no validation IDs; select
settings on a separate held-out training split, not the official test set.

Each `round_metrics.jsonl` entry contains the DWA before/after scores and
weights, per-layer means of the masks actually applied, raw/suppressed update
norms and cross-client cosine. `CROSS_VIEW_EVAL_PERIOD` enables AG/GA global
mAP on held-out training IDs only. With `VAL_FRACTION: 0`, this metric is
unavailable; no official test data are used during training. To compare
FedAvg and ablations fairly, use the same training split and evaluation rule.

For an equal-weight FedAvg control, use
`configs/Federated/cargo_full_fedavg_equal_seed42.yml`. It uses
`AGGREGATION_WEIGHTING: equal` and otherwise matches the full FedAvg baseline.
After training, `cargo_full_fedavg_equal_ft_seed42.yml` performs the same
10-epoch local fine-tuning as the other FT baselines. Evaluate the former with
`--models global` and the latter with `--models local`.

`tools/plot_dwa_weights.py` reads a DWA `round_metrics.jsonl` and a FedAvg
checkpoint to plot dynamic weights against the fixed sample-count weights,
plus the DWA clients' last-training-batch mAP and accuracy differences. These
batch metrics are aggregation inputs, not validation or test metrics. The
script also writes a CSV and refuses to overwrite an existing output folder.

To evaluate one personalized or independent client model on **both** query and
gallery views, use `tools/eval_fl.py --models local --local-model Aerial` (or
`--local-model Ground`). Without `--local-model`, local evaluation uses the
Aerial model for Aerial images and the Ground model for Ground images; its
cross-view metrics compare features from different models.

### DPS mask and aggregation-weight analysis

The optional `ANALYZE_DPS: true` records, in each round's
`round_metrics.jsonl`, element-weighted mask cosine, mask MAE, per-client mask
means and raw/suppressed update L2 norms for the whole floating-point backbone
parameters and each Transformer block. Metrics refer to the masks **applied in
that round**, generated after the preceding aggregation; round 1 uses identity
masks and its cosine/MAE are recorded as null. `update_norm_ratio` is
`||suppressed update|| / ||raw update||`; `suppression_fraction` is one minus
that ratio. Both are null for a zero raw norm. Buffers and local heads are not
included. The existing checkpoints do not preserve per-round local parameter
states and masks, so this analysis needs a new run; use
`configs/Federated/cargo_full_fedavg_dps_analysis_seed42.yml`.

After training, `tools/analyze_dps.py --log <round_metrics.jsonl> --output-dir
<new_directory>` writes backbone plots, Transformer-block heatmaps and a CSV.
The output directory must not exist. The same mask similarity can follow
mathematically from two-client weighted aggregation and min-max normalization;
it does not establish why a downstream test metric changed.

`tools/plot_dwa_weights.py` compares DWA with both sample-weighted FedAvg and
fixed 0.5/0.5 FedAvg Equal. It uses existing DWA round metrics and the FedAvg
checkpoint sample counts; no new training or test data are required.

### Cross-view feature-space analysis

`tools/analyze_feature_space.py` reads a YAML config and uses the same
seed-selected IDs and exact images for FedAvg global, FedAvg + FT, DWA global
and DWA + FT. It deduplicates query/gallery filenames, selects identities with
both views, and samples the same number of Aerial and Ground images per ID.
The default CARGO config is `cargo_full_feature_space_seed42.yml`. It verifies
training settings, train IDs, and FT checkpoint source paths before extraction.
Use a new OUTPUT directory for each run.

Embeddings are L2-normalized pre-neck `global_feature - view_feature`, matching
`tools/eval_fl.py`. Global extraction uses the global backbone for both views;
personalized extraction uses the Aerial backbone for Aerial images and Ground
backbone for Ground images. Metrics are computed in that original embedding
space: cosine means are pair-weighted over all Aerial × Ground pairs; the
centroid distance is the equal-ID mean of Euclidean distances between the
view-wise means of normalized feature vectors. These are exploratory results
on the selected test IDs, not on all identities or the official query protocol.

Each t-SNE panel is fitted independently with the same hyperparameters, so
absolute axes and geometric distances are not comparable between panels. The
manifest lists exact images and identity selection; `features.npz` and
`tsne_coordinates.npz` retain the numerical data. `metrics.csv` and
`metrics.json` contain original-space statistics. Local-view routing measures
the alignment of embeddings from two different models and does not establish a
single model's cross-view performance.
