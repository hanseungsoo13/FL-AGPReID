#!/usr/bin/env python3
"""Evaluate 20/40/60 checkpoints of global-backbone FedAvg runs."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch,yaml
from fastreid.federated.output_paths import reserve_run_directory
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.eval_camera_fl import extract
from tools.eval_camera_fl_fast import compute


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args();s=yaml.safe_load(Path(args.config).read_text());out=reserve_run_directory(s['EVAL_OUTPUT']);print('Output directory: {}'.format(out),flush=True)
    _,q,g=load_data(s)
    for r in s['EVAL_ROUNDS']:
        p=Path(s['OUTPUT'])/('round_%02d.pth'%r);c=torch.load(str(p),map_location='cpu')
        if c['round']!=r:raise ValueError('Checkpoint round mismatch')
        cs=dict(c['settings']);cs['DEVICE']=s['DEVICE'];cfg=make_cfg(cs,c['clients']['Aerial']['heads.weight'].shape[0],False)
        model=build_model(cfg);model.backbone.load_state_dict(c['global_backbone']);model.eval();print('Evaluating round {}'.format(r),flush=True)
        qf=extract(model,cfg,q,s['BATCH_SIZE']);gf=extract(model,cfg,g,s['BATCH_SIZE']);result=compute(q,g,qf.numpy(),gf.numpy(),s['DATASET']);result['round']=r;result['checkpoint']=str(p)
        (out/('round_%02d.json'%r)).write_text(json.dumps(result,indent=2,allow_nan=False));print('round={} overall={}'.format(r,result['overall']),flush=True)
        del model,c
    print('All requested rounds evaluated',flush=True)

if __name__=='__main__':main()
