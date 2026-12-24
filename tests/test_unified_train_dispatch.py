"""The shared CLI must explicitly select the intended model training backend."""
import pytest
from tools import train_fl


def test_resnet_backend_dispatches_to_resnet_training(monkeypatch):
    called = []
    monkeypatch.setattr(train_fl, 'train_resnet', lambda settings: called.append(settings))
    settings = {'BACKEND': 'torchvision_resnet50', 'CLIENT_GROUPING': 'view',
                'TRIPLET_WEIGHT': 1., 'TRIPLET_MARGIN': .3, 'NUM_INSTANCES': 2, 'BATCH_SIZE': 4}
    train_fl.train_from_settings(settings)
    assert called == [settings]


def test_fastreid_backend_is_default(monkeypatch):
    called = []
    monkeypatch.setattr(train_fl, 'train', lambda settings: called.append(settings))
    settings = {'DATASET': 'agreidv2', 'METHOD': 'fedavg', 'CLIENT_SPLIT': 'camera',
                'BATCH_SIZE': 4, 'INSTANCES': 2, 'ROUNDS': 2}
    train_fl.train_from_settings(settings)
    assert called == [settings]


def test_unknown_backend_fails():
    with pytest.raises(ValueError, match='BACKEND'):
        train_fl.train_from_settings({'BACKEND': 'unsupported'})


def test_example_resnet_configs_are_valid():
    import yaml
    from pathlib import Path
    from fastreid.federated.resnet50_fedavg import validate_legacy_settings
    for name in ('agreidv2_resnet50_camera_triplet_fedavg.yml',
                 'agreidv2_resnet50_view_triplet_fedavg.yml',
                 'agreidv2_resnet50_camera_triplet_meda.yml'):
        cfg = yaml.safe_load((Path('configs/Federated') / name).read_text())
        validate_legacy_settings(cfg)
