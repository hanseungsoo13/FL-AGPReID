# Controlled FL comparisons

- Reuse 60-round schedules and original configurations; stop after round 20 without changing the cosine horizon.
- Reuse AG-ReID v2 centralized round 20 and evaluate it using the camera protocol.
- Implement deterministic, per-identity equal-count exchanges preserving client image counts and class counts; audit actual identities with both views and disjoint assignment.
- Run CARGO mixed-view VDT and CARGO/CP2108 centralized camera ViT using separate GPUs and existing training code. Match centralized steps to the sum of per-camera steps; CP2108 uses RGB.
- Validate assignment and model-specific checkpoint formats; evaluate each using its existing protocol. CARGO VDT and camera ViT are different architectures and require separate centralized controls for causal comparison.
