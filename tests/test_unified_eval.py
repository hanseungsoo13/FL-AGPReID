"""Dispatch old checkpoint types through one evaluation entry point."""
import pytest
import torch
from tools import eval_federated


def test_dispatches_fastreid_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'fast.pth'
    torch.save({'round': 1, 'settings': {}, 'clients': {}, 'global_backbone': {}}, str(path))
    calls = []
    monkeypatch.setattr(eval_federated, 'evaluate_fastreid', lambda *args, **kwargs: calls.append((args, kwargs)))
    cfg = {'CHECKPOINT': str(path), 'OUTPUT': str(tmp_path / 'out.json'), 'BATCH_SIZE': 16, 'DEVICE': 'cpu', 'WORKERS': 0}
    eval_federated.evaluate(cfg)
    assert calls[0][0] == (str(path), str(tmp_path / 'out.json'))
    assert calls[0][1]['checkpoint']['round'] == 1
    assert {k: v for k, v in calls[0][1].items() if k != 'checkpoint'} == {'batch_size': 16, 'device': 'cpu', 'workers': 0}


def test_dispatches_resnet_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'res.pth'
    torch.save({'round': 1, 'config': {}, 'model': {}, 'heads': {}}, str(path))
    calls = []
    monkeypatch.setattr(eval_federated, 'evaluate_resnet', lambda settings, checkpoint: calls.append((settings, checkpoint)))
    cfg = {'CHECKPOINT': str(path), 'OUTPUT': str(tmp_path / 'out.json'), 'BATCH_SIZE': 16, 'DEVICE': 'cpu', 'WORKERS': 0}
    eval_federated.evaluate(cfg)
    assert calls[0][0] == cfg
    assert calls[0][1]['round'] == 1


def test_unknown_setting_fails_before_loading():
    with pytest.raises(ValueError, match='Unsupported'):
        eval_federated.evaluate({'EXTRA': 3})
