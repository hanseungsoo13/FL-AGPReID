# AG-ReIDv2 ResNet-50 centralized baseline

This is a new centralized run with the same YAML settings as
`resnet50_methods/agreidv2_centralized.yml` and a separate output directory.
The training code retains SGD momentum across epochs and saves the optimizer
state for resume. The old centralized checkpoint has no optimizer state and
remains available for evaluation, but cannot be exactly resumed by this run.
The base learning rate is 0.05 (backbone 0.005); no scheduler is configured.

The camera-partitioned records are merged before training. The resulting one
centralized checkpoint is shared by both view and camera FL comparisons.

Run on a free GPU from the repository root:

```bash
CUDA_VISIBLE_DEVICES=0 /root/workplace/miniconda3/envs/fastreid/bin/python -u \
  tools/train_fl.py --config-file configs/Federated/agreidv2_resnet50_centralized/train.yml
```

Evaluate the 150- or 300-epoch checkpoint, for example:

```bash
CUDA_VISIBLE_DEVICES=0 /root/workplace/miniconda3/envs/fastreid/bin/python -u \
  tools/eval_federated.py --config-file configs/Federated/agreidv2_resnet50_centralized/eval_0300.yml
```

Evaluation reports ALL, AA/GG/AG/GA and camera pairs, where applicable. If the
training output is automatically suffixed, update both `CHECKPOINT` and `OUTPUT`
in the evaluation YAML to the actual printed output directory. Verify data and
pretrained-weight paths on the execution host before starting.
