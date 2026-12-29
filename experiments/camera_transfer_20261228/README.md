# Camera confusion and update transfer: AG-ReIDv2

## Data and checkpoints

FedAvg, Prototype and FedRCL camera-based ResNet-50 checkpoints from rounds 150 and 300, seed 42, are recorded in the analysis scripts. Training identities are filtered to exclude official query/gallery identities by `fastreid.federated.data.load_data`. Test records combine official query and gallery, with identical basenames retained once. Features use the existing evaluation preprocessing and L2-normalized 512-dimensional embeddings; no flip augmentation is used.

## 1. `overlap.csv`

For each camera pair and split, restrict to IDs in both cameras. Compute and L2-normalize the mean embedding for each camera and ID, select the 10 most similar *other* IDs within each camera, and count the common IDs per target ID. For N shared IDs the random expected intersection is 100/(N-1). The adjusted fraction is `(observed_overlap/10 - 10/(N-1))/(1 - 10/(N-1))`. Rows also contain the uncorrected overlap, number of shared IDs, and chance expectation. The score is descriptive, not evidence of the visual features the network used.

## 2. `paired_matched_final.csv` and `transfer.csv`

For each checkpoint, execute exactly one additional round from the saved model, local classifier heads, and saved random state using the original local optimization, prototype generation, and sample-weighted aggregation. Save each local encoder and the aggregate. `replay_engine.py` copies the existing implementation with three analysis changes: it accepts the checkpoint's original configuration, saves local and aggregated states, and executes one round. For legacy FedAvg, MEDA warmup configuration fields are omitted because its warmup spans all original rounds. A round 300 start means an additional round 301, not the saved round 300 update. Re-execution across different hardware/libraries is not a claim of bit-for-bit recovery of a historical run.

Distance is cosine distance between L2-normalized embeddings. Within-ID distance averages distinct image pairs, and cross-ID distance averages all cross-image pairs. Separation is `mean(A,B) - (mean(A,A)+mean(B,B))/2`; larger is better. Each ID has at least two target-camera images. In `paired_matched_final.csv`, both cameras have at least two images per ID, the same fixed ID pairs are evaluated for both 0→2 and 2→0, and the hardest 10 other IDs per ID are selected using average baseline separation across cameras. Train/test pairs are matched by 20 bins over the overlapping range of that average baseline score, with equal numbers sampled per bin. The number of matched pairs, per-camera baseline scores, mean local/aggregate changes, and fractions for which both changes are positive are reported. Matching average difficulty does not ensure matching difficulty separately in both cameras. ID pairs share identities and are not independent observations. In particular only 3 pairs per split were matched at Prototype 300.

`transfer.csv` independently selects and matches hard pairs for every source/target camera direction, including camera 3. The candidate training IDs occur in the source camera; simulation of the saved sampler state indicates all camera 0 and 2 IDs were drawn in these rounds, but camera 3 missed four IDs after the 150 checkpoints. The table does not exclude those four. Aggregate changes reflect all three clients, so they cannot isolate a specific client's contribution. Local encoders include locally updated BatchNorm statistics, which may affect cross-camera performance. Comparisons are descriptive from one seed and one additional round at each starting checkpoint.

## Supplement: `paired_allhard_final.csv`

The same paired-camera computation without difficulty matching, retaining all unique hard pairs for each split. Train and test have different starting difficulty distributions, so their results are descriptive and must not be interpreted as a matched causal comparison. CSVs contain counts and baseline separations.

## Files

- `overlap.py` / `overlap.log`: feature extraction and confusion overlap.
- `make_replay.py`, `replay_engine.py`, `replay.py`, and `replay.log`: one-round local replay.
- `paired.py` / `paired_fedrcl.py`: matched pairs; `paired_allhard_*.py`: unmatched supplement.
- `transfer.py` / `transfer.log`: separate camera directions with matched difficulty.
- `replay_*` directories: local and aggregated encoder state dictionaries.
- The initially combined paired jobs were intentionally stopped after their required rows were completed elsewhere; their interrupted exit statuses are expected. Final merged CSV files contain 12 rows each.
