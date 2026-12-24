"""Compatibility sampler and loss used by the legacy ResNet triplet runs."""
import random
import torch
from torch.utils.data import Sampler


class IdentityBatchSampler(Sampler):
    """Sample P identities and K images per identity for batch-hard triplet."""
    def __init__(self, dataset, batch_size, instances):
        if instances < 2 or batch_size % instances or batch_size // instances < 2:
            raise ValueError('Triplet batches require at least two identities and two images per identity')
        self.instances = instances
        self.identities_per_batch = batch_size // instances
        self.by_identity = {}
        for index, (_, pid, _) in enumerate(dataset.records):
            self.by_identity.setdefault(pid, []).append(index)
        self.identities = list(self.by_identity)
        if len(self.identities) < self.identities_per_batch:
            raise ValueError('Not enough identities for a triplet batch')
        self.batches = len(dataset) // batch_size

    def __len__(self):
        return self.batches

    def __iter__(self):
        for _ in range(self.batches):
            batch = []
            for pid in random.sample(self.identities, self.identities_per_batch):
                indices = self.by_identity[pid]
                batch.extend(random.sample(indices, self.instances) if len(indices) >= self.instances
                             else random.choices(indices, k=self.instances))
            yield batch


def batch_hard_triplet(features, labels, margin):
    distances = torch.cdist(features, features, p=2)
    same = labels[:, None].eq(labels[None, :])
    positive = same & ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    negative = ~same
    if not positive.any(dim=1).all() or not negative.any(dim=1).all():
        raise ValueError('Triplet batch requires a positive and negative for every sample')
    hardest_positive = distances.masked_fill(~positive, float('-inf')).max(dim=1)[0]
    hardest_negative = distances.masked_fill(~negative, float('inf')).min(dim=1)[0]
    return torch.relu(hardest_positive - hardest_negative + margin).mean()
