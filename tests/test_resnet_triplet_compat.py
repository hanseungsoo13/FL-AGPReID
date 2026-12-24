"""Preserve the ResNet triplet experiment's loss and batch sampling behavior."""
import random
import pytest
import torch
from fastreid.federated.resnet_triplet import IdentityBatchSampler, batch_hard_triplet


class Dataset:
    def __init__(self):
        self.records = [('a', 1, 0), ('b', 1, 0), ('c', 2, 0), ('d', 2, 0), ('e', 3, 0)]
    def __len__(self):
        return len(self.records)


def test_sampler_is_repeatable_and_has_two_images_per_identity():
    random.seed(42)
    sampler = IdentityBatchSampler(Dataset(), batch_size=4, instances=2)
    batches = list(sampler)
    assert len(batches) == 1
    labels = [sampler.by_identity[pid] for pid in sampler.identities]
    assert batches == [[4, 4, 0, 1]]
    assert len(labels) == 3


def test_batch_hard_loss_and_gradient():
    x = torch.tensor([[0., 0.], [1., 0.], [3., 0.], [5., 0.]], requires_grad=True)
    labels = torch.tensor([0, 0, 1, 1])
    loss = batch_hard_triplet(x, labels, 1.5)
    assert loss.item() == pytest.approx(.5)
    loss.backward()
    assert torch.isfinite(x.grad).all()


def test_singleton_identity_is_rejected():
    with pytest.raises(ValueError, match='positive and negative'):
        batch_hard_triplet(torch.randn(3, 2), torch.tensor([0, 1, 1]), .3)


def test_legacy_sampler_and_triplet_equivalence():
    import importlib.util
    from pathlib import Path
    path = Path('/root/workplace/project/FL-AGReID/MEDA/agreid_meda.py')
    if not path.exists():
        pytest.skip('Legacy MEDA adapter is not available')
    spec = importlib.util.spec_from_file_location('legacy_meda_adapter', str(path))
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    for seed in (0, 1, 42, 999):
        random.seed(seed)
        old = list(legacy.IdentityBatchSampler(Dataset(), 4, 2))
        random.seed(seed)
        new = list(IdentityBatchSampler(Dataset(), 4, 2))
        assert old == new
    torch.manual_seed(42)
    old_x = torch.randn(8, 5, requires_grad=True)
    new_x = old_x.detach().clone().requires_grad_(True)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    old_loss = legacy.batch_hard_triplet(old_x, labels, .3)
    new_loss = batch_hard_triplet(new_x, labels, .3)
    old_loss.backward()
    new_loss.backward()
    torch.testing.assert_allclose(old_loss, new_loss, rtol=0, atol=0)
    torch.testing.assert_allclose(old_x.grad, new_x.grad, rtol=0, atol=0)
