"""Recognize the two existing checkpoint schemas without fabricating resume state."""
import pytest
import torch
from fastreid.federated.checkpoints import load_checkpoint


def test_fastreid_checkpoint_can_be_read(tmp_path):
    path = tmp_path / 'a.pth'
    original = {'round': 3, 'settings': {'METHOD': 'fedavg'},
                'global_backbone': {'w': torch.tensor([1.])}, 'clients': {}}
    torch.save(original, str(path))
    kind, checkpoint = load_checkpoint(path)
    assert kind == 'fastreid'
    assert checkpoint['round'] == 3
    assert 'random_state' not in checkpoint


def test_resnet_checkpoint_keeps_original_contents(tmp_path):
    path = tmp_path / 'b.pth'
    original = {'round': 2, 'config': {}, 'model': {'w': torch.tensor([1.])}, 'heads': {}}
    torch.save(original, str(path))
    kind, checkpoint = load_checkpoint(path, expected='resnet')
    assert kind == 'resnet'
    assert checkpoint.keys() == original.keys()


def test_unsupported_and_wrong_schema_fail(tmp_path):
    path = tmp_path / 'bad.pth'
    torch.save({'round': 1}, str(path))
    with pytest.raises(ValueError, match='Unsupported'):
        load_checkpoint(path)
    torch.save({'round': 1, 'config': {}, 'model': {}, 'heads': {}}, str(path))
    with pytest.raises(ValueError, match='Expected'):
        load_checkpoint(path, expected='fastreid')
