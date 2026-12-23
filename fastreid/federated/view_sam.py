"""SAM helpers for view-partitioned ReID experiments."""
import random
from collections import defaultdict
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler
from fastreid.data.build import fast_batch_collator
from fastreid.data.common import CommDataset
from fastreid.data.transforms import build_transforms


def trajectory_direction(previous, current):
    return {k: previous[k].float() - current[k].float() for k in previous if k in current and current[k].is_floating_point()}


def perturb_parameters(params, direction, rho):
    if rho < 0: raise ValueError('SAM rho must be nonnegative')
    keys = [k for k in direction if k in params]
    if not keys: return {}
    n = torch.sqrt(sum(direction[k].detach().float().square().sum() for k in keys))
    if not torch.isfinite(n): raise ValueError('Non-finite SAM direction')
    if n.item() == 0 or rho == 0: return {}
    saved = {k: params[k].detach().clone() for k in keys}
    with torch.no_grad():
        for k in keys: params[k].add_(direction[k].to(params[k].device, params[k].dtype), alpha=rho / n.item())
    return saved


def restore_parameters(params, saved):
    with torch.no_grad():
        for k, value in saved.items(): params[k].copy_(value)


def cross_view_triplet(features, labels, views):
    dist = torch.cdist(features.float(), features.float(), p=2)
    cross = views[:, None] != views[None, :]
    positive = cross & (labels[:, None] == labels[None, :])
    negative = cross & (labels[:, None] != labels[None, :])
    valid = positive.any(1) & negative.any(1)
    if not valid.any(): raise ValueError('Oracle batch requires cross-view positives and negatives')
    hardest_pos = dist.masked_fill(~positive, -float('inf')).max(1).values[valid]
    hardest_neg = dist.masked_fill(~negative, float('inf')).min(1).values[valid]
    return F.softplus(hardest_pos-hardest_neg).mean()


class OracleBatchSampler(Sampler):
    def __init__(self, items, identities, per_view):
        self.groups = defaultdict(lambda: defaultdict(list))
        for i, (_, pid, _, view) in enumerate(items): self.groups[pid][view].append(i)
        self.ids = [p for p,v in self.groups.items() if v['Aerial'] and v['Ground']]
        self.identities, self.per_view = identities, per_view
        if identities < 2 or per_view < 1 or len(self.ids) < identities:
            raise ValueError('Not enough IDs shared by the two views for the Oracle batch')
    def __iter__(self):
        while True:
            batch=[]
            for pid in random.sample(self.ids, self.identities):
                for view in ('Aerial', 'Ground'):
                    batch.extend(random.choices(self.groups[pid][view], k=self.per_view))
            yield batch
    def __len__(self): return 2**31


def make_oracle_loader(cfg, data, identities, per_view, dataset):
    ds = CommDataset(data, build_transforms(cfg, is_train=True), relabel=True,
                     image_format='RGB' if dataset == 'cp2108' else None)
    return DataLoader(ds, batch_sampler=OracleBatchSampler(data, identities, per_view),
                      num_workers=cfg.DATALOADER.NUM_WORKERS, collate_fn=fast_batch_collator)


def oracle_loss(model, batch):
    images=batch['images'].to(model.device)
    images=(images-model.pixel_mean)/model.pixel_std
    labels=batch['targets'].to(model.device)
    views=torch.tensor([0 if v == 'Aerial' else 1 for v in batch['viewids']], device=model.device)
    features=model.backbone(images).flatten(1)
    return cross_view_triplet(features, labels, views)
