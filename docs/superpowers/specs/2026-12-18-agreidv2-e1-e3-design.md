# AG-ReID v2 camera-client E1–E3 experiments

## Goal and shared baseline
Compare MOON, global prototype alignment, and FedRCL against the existing camera FedAvg baseline using Cam0, Cam2 and Cam3. Retain the baseline's train/test split, ViT initialization, local classifier, CE and triplet losses, sample-weighted backbone averaging, seed 42, 60 rounds, one local epoch, batch size 64, learning-rate schedule and evaluation protocol. Use separate YAML settings and output directories. Evaluate each final checkpoint with the existing camera evaluator.

## Method choices
- E1: model contrastive loss using the current shared backbone representation, frozen incoming global backbone as positive and previous-round local backbone as negative; use cosine similarity, temperature 0.5, coefficient 1.0. The first round has no previous local model and skips this term.
- E2: each client computes prototypes of its own training identities using the frozen incoming global encoder at the start of each round. A FedProc-inspired local prototype contrastive loss uses the matching prototype as positive and other local prototypes as negatives; temperature 0.1 and coefficient 1.0. No prototypes or class mappings are exchanged.
- E3: implement the FedRCL relaxed supervised contrastive loss on ViT intermediate CLS features at transformer blocks 3, 6, 9 and 12, averaged across levels. Use temperature 0.05, similarity threshold 0.7 and divergence weight 1.0, following the paper's loss hyperparameters; add to CE and triplet with coefficient 1.0. These ViT layers adapt the paper's ResNet multilevel method.

## Alternatives and tradeoffs
Using only final-layer FedRCL features is simpler but omits the paper's multilevel component. Prototype contrast uses other identities only within the same client, following the user’s stated problem setting. Hyperparameter choices are explicit defaults, not tuned results.

## Verification and execution
Test loss behavior, identity mapping, absent prototypes, and checkpoint state; then perform short GPU smoke runs before full runs. Recheck GPUs immediately before launching E1, E2 and E3 on GPUs 3, 4 and 5 respectively in separate persistent tmux sessions. Record commands, settings, paths and startup status. The 60-round runs must not be represented as complete before they actually finish.

## User amendment
E2 is changed: at the start of each round, each client computes prototypes for its own identities using the frozen incoming global encoder and its own training data. Use a FedProc-inspired positive/negative prototype contrastive loss, without sharing prototype labels or prototypes across clients. This is a local-prototype variant, not a FedProto or FedProc reproduction. It applies from the first round.
