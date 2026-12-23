#!/usr/bin/env python3
"""FedAvg with one direction from separately computed view prototype means."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import torch
from torch.utils.data import DataLoader
from fastreid.data.common import CommDataset
from fastreid.data.build import fast_batch_collator
from fastreid.data.transforms import build_transforms
from fastreid.modeling import build_model
from fastreid.federated.training import make_cfg
from fastreid.federated.rng import preserve_rng
from experiments.oracle_view_perturbation_20261221 import train_oracle_view as original


def mean_prototype(sums, counts):
    if (counts <= 0).any(): raise ValueError('Missing local ID prototype')
    return (sums / counts[:, None]).mean(dim=0)


def mean_directions(settings, data, clients, cfg, global_backbone):
    # Each client averages its own ID prototypes, without any cross-client ID matching.
    with preserve_rng():
        model=build_model(make_cfg(settings,len({x[1] for x in clients['Aerial']}),False))
        model.backbone.load_state_dict(global_backbone); model.eval()
        means={}; num_ids={}
        with torch.no_grad():
            for view in ('Aerial','Ground'):
                ds=CommDataset(clients[view],build_transforms(cfg,is_train=False),relabel=True)
                loader=DataLoader(ds,batch_size=settings['BATCH_SIZE'],num_workers=settings['WORKERS'],collate_fn=fast_batch_collator)
                sums=torch.zeros((ds.num_classes,cfg.MODEL.BACKBONE.FEAT_DIM),device=model.device)
                counts=torch.zeros(ds.num_classes,device=model.device)
                for batch in loader:
                    images=batch['images'].to(model.device)
                    images=(images-model.pixel_mean)/model.pixel_std
                    labels=batch['targets'].to(model.device)
                    features=model.backbone(images).flatten(1).float()
                    sums.index_add_(0,labels,features)
                    counts.index_add_(0,labels,torch.ones_like(labels,dtype=torch.float))
                means[view]=mean_prototype(sums,counts);num_ids[view]=ds.num_classes
                print('mean_view client={} local_ids={} images={}'.format(view,ds.num_classes,len(clients[view])),flush=True)
        delta=(means['Ground']-means['Aerial']).detach()
        print('mean_view direction_norm={:.6f}'.format(delta.norm().item()),flush=True)
        return {view:(delta.expand(num_ids[view],-1),torch.ones(num_ids[view],dtype=torch.bool,device=model.device)) for view in ('Aerial','Ground')}

if __name__=='__main__':
    original.directions_for_round=mean_directions
    original.main()
