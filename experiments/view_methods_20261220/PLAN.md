# Aerial/Ground two-client FL methods

- Reuse existing camera objective implementations unmodified: FedAvg, MOON, local-prototype contrast, and FedRCL adaptation.
- Use camera ViT backbone settings for both CARGO and CP2108; split training data by view; FedAvg aggregates by image count.
- Reuse CP2108 two-view FedAvg checkpoint. Train CARGO FedAvg and MOON/prototype/FedRCL for both datasets.
- Retain existing 60-round cosine horizon; run to round 20 for a first comparison; no rescaling to 20 rounds.
- Test the isolated trainer adaptation and existing losses; run short smoke tests, verify finite losses and two clients before launching long jobs.
- Evaluate all checkpoints with the existing official query/gallery protocol. Log each job, GPU, checkpoint, exit, and evaluation output; monitor without interrupting unrelated jobs.
