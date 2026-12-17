#!/usr/bin/env python3
"""Extract all manifest images with a single independent client model."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import yaml
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.eval_fl import extract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-file', required=True)
    args = parser.parse_args()
    with open(args.config_file) as f:
        settings = yaml.safe_load(f)
    output = Path(settings['OUTPUT'])
    if output.exists():
        raise FileExistsError(output)
    with open(settings['MANIFEST']) as f:
        manifest = json.load(f)
    items = [(x['path'], x['id'], x['camera'], x['view']) for x in manifest['samples']]
    checkpoint = torch.load(settings['CHECKPOINT'], map_location='cpu')
    client = settings['CLIENT']
    state = checkpoint['clients'][client]
    config = checkpoint['settings'].copy()
    config['DEVICE'] = settings['DEVICE']
    cfg = make_cfg(config, state['heads.weight'].shape[0], False)
    model = build_model(cfg)
    model.load_state_dict(state)
    if settings.get('GLOBAL_BACKBONE', False):
        if checkpoint.get('global_backbone') is None:
            raise ValueError('GLOBAL_BACKBONE requested, but checkpoint has no global backbone')
        model.backbone.load_state_dict(checkpoint['global_backbone'])
    model.eval()
    print('Extracting %d images with %s client' % (len(items), client), flush=True)
    vectors = extract(model, cfg, items, settings['BATCH_SIZE']).numpy()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(output), features=vectors,
                        labels=np.asarray([x[1] for x in items]),
                        views=np.asarray([x[3] for x in items]))
    print('Saved', output, vectors.shape, flush=True)


if __name__ == '__main__':
    main()
