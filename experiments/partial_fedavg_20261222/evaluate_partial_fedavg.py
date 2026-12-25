#!/usr/bin/env python3
"""Evaluate stored partial-FedAvg checkpoints with image-view routing."""
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
import yaml
from fastreid.federated.output_paths import reserve_run_directory
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.federated.partial_aggregation import compose_client_backbone
from fastreid.modeling import build_model
from tools.cargo_view_routed_early import routed_extract
from tools.eval_camera_fl_fast import compute


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args();s=yaml.safe_load(Path(args.config).read_text())
    out=reserve_run_directory(s['EVAL_OUTPUT']);print('Output directory: {}'.format(out),flush=True)
    _,q,g=load_data(s)
    for n in s['EVAL_ROUNDS']:
        path=Path(s['OUTPUT'])/('round_%02d.pth'%n);c=torch.load(str(path),map_location='cpu')
        if c['round']!=n or c['settings'].get('LOCAL_BLOCKS')!=s['LOCAL_BLOCKS']:raise ValueError('Unexpected checkpoint')
        settings=dict(c['settings']);settings['DEVICE']=s['DEVICE']
        cfg=make_cfg(settings,c['clients']['Aerial']['heads.weight'].shape[0],False);model=build_model(cfg);model.eval()
        states={}
        for name in ('Aerial','Ground'):
            local={k[len('backbone.'):]:v for k,v in c['clients'][name].items() if k.startswith('backbone.')}
            states[name]=compose_client_backbone(c['global_backbone'],local,{i-1 for i in s['LOCAL_BLOCKS']})
        print('Evaluating round {}'.format(n),flush=True)
        qf=routed_extract(model,cfg,q,states,s['BATCH_SIZE']);gf=routed_extract(model,cfg,g,states,s['BATCH_SIZE'])
        result=compute(q,g,qf.numpy(),gf.numpy(),s['DATASET']);result['models']='view-routed local L1-6 + shared global backbone';result['checkpoint']=str(path);result['round']=n
        (out/('round_%02d.json'%n)).write_text(json.dumps(result,indent=2,allow_nan=False))
        print('round={} overall={}'.format(n,result['overall']),flush=True)
        del model,c,states
    print('All requested rounds evaluated',flush=True)

if __name__=='__main__':main()
