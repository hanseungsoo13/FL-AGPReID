#!/usr/bin/env python3
"""Evaluate each pre-aggregation client backbone against the same test set."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
import yaml
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.eval_camera_fl import extract
from tools.eval_camera_fl_fast import compute


def select_backbone(checkpoint, name):
    if name == 'global': return checkpoint['global_backbone']
    return {key[len('backbone.'):]: value for key, value in checkpoint['clients'][name].items() if key.startswith('backbone.')}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config-file',required=True);args=parser.parse_args()
    config=yaml.safe_load(Path(args.config_file).read_text()); output=Path(config['OUTPUT']);output.mkdir(parents=True,exist_ok=True)
    for job in config['CHECKPOINTS']:
        checkpoint=torch.load(job['PATH'],map_location='cpu')
        if checkpoint['round'] != job['ROUND']:raise ValueError('Checkpoint round mismatch: '+job['PATH'])
        settings=dict(checkpoint['settings']);settings['DEVICE']=config['DEVICE'];_,query,gallery=load_data(settings)
        print('{} sizes={}'.format(job['NAME'],checkpoint['sizes']),flush=True)
        for name in config.get('MODELS', ['Cam0', 'Cam2', 'Cam3']):
            target=output/(job['NAME']+'_'+name+'.json')
            if target.exists():print('Skipping {}'.format(target),flush=True);continue
            client = next(iter(checkpoint['clients'].values())) if name == 'global' else checkpoint['clients'][name]
            cfg=make_cfg(settings,client['heads.weight'].shape[0],False)
            model=build_model(cfg);model.backbone.load_state_dict(select_backbone(checkpoint,name));model.eval()
            print('{} {} extracting query={} gallery={}'.format(job['NAME'],name,len(query),len(gallery)),flush=True)
            image_format = 'RGB' if settings['DATASET'] == 'cp2108' else None
            q=extract(model,cfg,query,config['BATCH_SIZE'],image_format).numpy();g=extract(model,cfg,gallery,config['BATCH_SIZE'],image_format).numpy()
            del model;torch.cuda.empty_cache(); print('{} {} computing metrics'.format(job['NAME'],name),flush=True)
            result=compute(query,gallery,q,g,settings['DATASET'],config['SCORE_BATCH_SIZE']);result['models']=name;result['checkpoint']=job
            result['description']='Backbone evaluated on all official query/gallery images; classifier not used.'
            with target.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
            print('{} {} complete {}'.format(job['NAME'],name,target),flush=True)
        del checkpoint

if __name__=='__main__':main()
