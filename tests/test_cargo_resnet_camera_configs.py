from pathlib import Path

import pytest
import yaml

from fastreid.federated.resnet50_fedavg import load_splits, validate_legacy_settings


CONFIGS = Path('configs/Federated/cargo_resnet50_camera')


@pytest.mark.parametrize('name', ['centralized', 'fedavg', 'moon', 'prototype', 'fedrcl'])
def test_camera_experiment_config(name):
    cfg = yaml.safe_load((CONFIGS / (name + '.yml')).read_text())
    validate_legacy_settings(cfg)
    assert cfg['DATASET'] == 'cargo'
    assert cfg['BACKEND'] == 'torchvision_resnet50'
    assert cfg['METHOD'] == ('centralized' if name == 'centralized' else 'fedavg')
    assert cfg['CLIENT_GROUPING'] == ('view' if name == 'centralized' else 'camera')
    assert cfg['ROUNDS'] == 300 and cfg['LOCAL_EPOCHS'] == 1
    assert cfg['BATCH_SIZE'] == 32 and cfg['NUM_INSTANCES'] == 4
    assert cfg['LR'] == .05 and cfg['TRIPLET_WEIGHT'] == 1.0
    if name in ('moon', 'prototype', 'fedrcl'):
        assert cfg['OBJECTIVE'] == name and cfg['OBJECTIVE_WEIGHT'] == 1.0


def test_cargo_camera_split_covers_same_training_records_as_centralized():
    root = Path('~/dataset/ReID/CARGO').expanduser()
    if not root.is_dir():
        pytest.skip('CARGO dataset unavailable')
    cameras, q1, g1 = load_splits(root, 'cargo', 'camera')
    views, q2, g2 = load_splits(root, 'cargo', 'view')
    assert len(cameras) == 13 and len(views) == 2
    assert all(len(v) >= 32 and len({r[1] for r in v}) >= 8 for v in cameras.values())
    assert sorted(r for records in cameras.values() for r in records) == sorted(r for records in views.values() for r in records)
    assert q1 == q2 and g1 == g2


@pytest.mark.parametrize('name', ['centralized', 'fedavg', 'moon', 'prototype', 'fedrcl'])
def test_camera_config_runs_two_small_rounds(tmp_path, monkeypatch, name):
    import torch
    from fastreid.federated import resnet_training as training
    from tests.test_resnet_methods import Samples, TinyEncoder

    cfg = yaml.safe_load((CONFIGS / (name + '.yml')).read_text())
    cfg.update({'DEVICE': 'cpu', 'ROUNDS': 2, 'SAVE_EVERY': 1, 'WORKERS': 0,
                'MAX_BATCHES': 1, 'OUTPUT': str(tmp_path / name)})
    cameras = {cam: [('unused', pid, cam) for pid in range(8) for _ in range(4)]
               for cam in range(13)}
    views = {'A': [r for cam in range(5) for r in cameras[cam]],
             'G': [r for cam in range(5, 13) for r in cameras[cam]]}
    monkeypatch.setattr(training, 'load_splits', lambda root, dataset, grouping:
                        (views if grouping == 'view' else cameras, [], []))
    monkeypatch.setattr(training, 'Images', Samples)
    monkeypatch.setattr(training, 'Encoder', TinyEncoder)
    training.train(cfg)
    result = torch.load(str(tmp_path / name / 'round_0002.pth'), map_location='cpu')
    assert result['round'] == 2
    assert len(result['heads']) == (1 if name == 'centralized' else 13)
    if name == 'centralized':
        assert result['optimizer_state']['state']
    if name == 'moon':
        assert len(result['previous_models']) == 13


@pytest.mark.parametrize('name', ['centralized', 'fedavg', 'moon', 'prototype', 'fedrcl'])
@pytest.mark.parametrize('round_number', [150, 300])
def test_evaluation_points_to_corresponding_checkpoint(name, round_number):
    cfg = yaml.safe_load((CONFIGS / (name + '.yml')).read_text())
    path = CONFIGS / 'evaluation' / ('{}_round{:04}.yml'.format(name, round_number))
    evaluation = yaml.safe_load(path.read_text())
    assert evaluation['CHECKPOINT'] == str(Path(cfg['OUTPUT']) / ('round_{:04}.pth'.format(round_number)))
    assert Path(evaluation['OUTPUT']).parent == Path(cfg['OUTPUT'])
