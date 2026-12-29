"""Exercise ResNet objectives and centralized mode through the real round runner."""
import torch
import pytest
from torch import nn
from torch.utils.data import Dataset

from fastreid.federated.resnet50_fedavg import validate_legacy_settings


@pytest.mark.parametrize('objective', ['moon', 'prototype', 'shared_prototype', 'fedrcl'])
def test_resnet_method_config_is_supported(objective):
    cfg = {'METHOD': 'fedavg', 'OBJECTIVE': objective, 'OBJECTIVE_WEIGHT': 1.,
           'OBJECTIVE_TEMPERATURE': .1, 'TRIPLET_WEIGHT': 1.,
           'TRIPLET_MARGIN': .3, 'NUM_INSTANCES': 2, 'BATCH_SIZE': 4}
    if objective == 'fedrcl':
        cfg.update({'RCL_LAYERS': [1, 2, 3, 4], 'RCL_THRESHOLD': .7, 'RCL_BETA': 1.})
    validate_legacy_settings(cfg)


def test_centralized_cannot_apply_federated_objective():
    with pytest.raises(ValueError):
        validate_legacy_settings({'METHOD': 'centralized', 'OBJECTIVE': 'moon'})


class Samples(Dataset):
    def __init__(self, records, training):
        self.records = records
        self.labels = {pid: i for i, pid in enumerate(sorted({r[1] for r in records}))}
    def __len__(self):
        return len(self.records)
    def __getitem__(self, index):
        _, pid, camera = self.records[index]
        return torch.full((3, 4, 4), float(pid + camera) / 10), self.labels[pid]


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Conv2d(3, 4, 1)
        self.layer2 = nn.Conv2d(4, 4, 1)
        self.layer3 = nn.Conv2d(4, 4, 1)
        self.layer4 = nn.Conv2d(4, 4, 1)
    def forward(self, x):
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            x = torch.relu(layer(x))
        return x.mean((2, 3))


class TinyEncoder(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        self.backbone = TinyBackbone()
        self.bottleneck = nn.Linear(4, 512)
    def forward(self, x):
        return self.bottleneck(self.backbone(x))


@pytest.mark.parametrize('method,objective', [('centralized', 'baseline'), ('fedavg', 'moon'), ('fedavg', 'prototype'), ('fedavg', 'shared_prototype'), ('fedavg', 'fedrcl')])
def test_resnet_training_paths_save_valid_checkpoint(tmp_path, monkeypatch, method, objective):
    from fastreid.federated import resnet_training as training
    groups = {cam: [('x', pid, cam) for pid in (1, 2) for _ in range(2)] for cam in (0, 2)}
    monkeypatch.setattr(training, 'load_splits', lambda *args: (groups, [], []))
    monkeypatch.setattr(training, 'Images', Samples)
    monkeypatch.setattr(training, 'Encoder', TinyEncoder)
    cfg = {'DATASET': 'agreidv2', 'DATA_ROOT': 'unused', 'PRETRAIN': 'unused',
           'DEVICE': 'cpu', 'SEED': 42, 'ROUNDS': 2, 'LOCAL_EPOCHS': 1,
           'BATCH_SIZE': 4, 'WORKERS': 0, 'LR': .005, 'SAVE_EVERY': 1,
           'SAVE_AFTER': 0, 'CLIENT_GROUPING': 'camera', 'NUM_INSTANCES': 2,
           'TRIPLET_MARGIN': .3, 'TRIPLET_WEIGHT': 1., 'METHOD': method,
           'BACKEND': 'torchvision_resnet50', 'OUTPUT': str(tmp_path / 'out')}
    if objective != 'baseline':
        cfg.update({'OBJECTIVE': objective, 'OBJECTIVE_WEIGHT': 1., 'OBJECTIVE_TEMPERATURE': .1})
    if objective == 'fedrcl':
        cfg.update({'RCL_LAYERS': [1, 2, 3, 4], 'RCL_THRESHOLD': .7, 'RCL_BETA': 1.})
    training.train(cfg)
    ckpt = torch.load(str(tmp_path / 'out' / 'round_0002.pth'), map_location='cpu')
    assert ckpt['round'] == 2
    assert set(ckpt['heads']) == ({'central'} if method == 'centralized' else {0, 2})
    if objective == 'moon':
        assert set(ckpt['previous_models']) == {0, 2}
        resumed_cfg = dict(cfg, OUTPUT=str(tmp_path / 'resumed'),
                           RESUME_CHECKPOINT=str(tmp_path / 'out' / 'round_0001.pth'))
        training.train(resumed_cfg)
        resumed = torch.load(str(tmp_path / 'resumed' / 'round_0002.pth'), map_location='cpu')
        for key in ckpt['model']:
            torch.testing.assert_allclose(ckpt['model'][key], resumed['model'][key], rtol=0, atol=0)
    assert all(torch.isfinite(t).all() for t in ckpt['model'].values() if t.is_floating_point())


def test_shared_prototypes_average_by_identity():
    from fastreid.federated.camera_objectives import average_prototypes
    # Identity 7 is row 1 for camera 0 and row 0 for camera 2.
    shared = average_prototypes({0: torch.tensor([[1., 1.], [2., 0.]]), 2: torch.tensor([[4., 2.], [9., 9.]])},
                                {0: {5: 0, 7: 1}, 2: {7: 0, 8: 1}})
    assert {pid: value.tolist() for pid, value in shared.items()} == {5: [1., 1.], 7: [3., 1.], 8: [9., 9.]}


def test_cameras_train_toward_the_same_shared_prototype(tmp_path, monkeypatch):
    from fastreid.federated import resnet_training as training
    # Identity 2 is in both cameras; 1 and 3 are in one camera each.
    groups = {0: [('x', pid, 0) for pid in (1, 2) for _ in range(2)], 2: [('x', pid, 2) for pid in (2, 3) for _ in range(2)]}
    monkeypatch.setattr(training, 'load_splits', lambda *args: (groups, [], []))
    monkeypatch.setattr(training, 'Images', Samples)
    monkeypatch.setattr(training, 'Encoder', TinyEncoder)
    banks, original = [], training.prototype_loss
    monkeypatch.setattr(training, 'prototype_loss', lambda f, y, p, t: banks.append(p.clone()) or original(f, y, p, t))
    training.train({'DATASET': 'agreidv2', 'DATA_ROOT': 'unused', 'PRETRAIN': 'unused', 'DEVICE': 'cpu', 'SEED': 42,
                    'ROUNDS': 1, 'LOCAL_EPOCHS': 1, 'BATCH_SIZE': 4, 'WORKERS': 0, 'LR': .005, 'SAVE_EVERY': 1,
                    'METHOD': 'fedavg', 'OBJECTIVE': 'shared_prototype', 'OBJECTIVE_WEIGHT': 1.,
                    'OBJECTIVE_TEMPERATURE': .1, 'OUTPUT': str(tmp_path / 'out')})
    camera0, camera2 = banks
    assert torch.equal(camera0[1], camera2[0])
    assert not torch.equal(camera0[0], camera2[1])


def test_eight_experiment_configs_are_complete():
    from pathlib import Path
    import yaml
    root = Path('configs/Federated/resnet50_methods')
    assert len(list(root.glob('*.yml'))) == 8
    for dataset, split in [('agreidv2', 'camera'), ('cargo', 'view')]:
        for method in ('centralized', 'moon', 'prototype', 'fedrcl'):
            cfg = yaml.safe_load((root / ('{}_{}.yml'.format(dataset, method))).read_text())
            validate_legacy_settings(cfg)
            assert cfg['DATASET'] == dataset and cfg['CLIENT_GROUPING'] == split
            assert cfg['ROUNDS'] == 300 and cfg['TRIPLET_WEIGHT'] == 1.
            assert cfg['METHOD'] == ('centralized' if method == 'centralized' else 'fedavg')
            if method != 'centralized':
                assert cfg['OBJECTIVE'] == method


def test_moon_resume_requires_previous_models():
    from fastreid.federated.resnet_training import _validate_resume
    cfg = {'METHOD': 'fedavg', 'OBJECTIVE': 'moon'}
    checkpoint = {'round': 1, 'config': cfg, 'random_state': None, 'numpy_state': None,
                  'torch_state': None, 'cuda_states': [], 'covariance': None}
    with pytest.raises(ValueError, match='previous client models'):
        _validate_resume(checkpoint, cfg)


@pytest.mark.parametrize('bad', [
    {'RCL_LAYERS': [1, 5], 'RCL_THRESHOLD': .7, 'RCL_BETA': 1.},
    {'RCL_LAYERS': [1, 1], 'RCL_THRESHOLD': .7, 'RCL_BETA': 1.},
    {'RCL_LAYERS': [1], 'RCL_THRESHOLD': float('nan'), 'RCL_BETA': 1.},
])
def test_fedrcl_invalid_stages_are_rejected(bad):
    cfg = {'METHOD': 'fedavg', 'OBJECTIVE': 'fedrcl', 'OBJECTIVE_WEIGHT': 1.,
           'OBJECTIVE_TEMPERATURE': .05, 'TRIPLET_WEIGHT': 1.,
           'TRIPLET_MARGIN': .3, 'NUM_INSTANCES': 2, 'BATCH_SIZE': 4}
    cfg.update(bad)
    with pytest.raises(ValueError):
        validate_legacy_settings(cfg)


def test_centralized_manifest_describes_shared_classifier():
    from fastreid.federated.report import resnet_manifest
    report = resnet_manifest({'METHOD': 'centralized', 'DATASET': 'cargo', 'LR': .05})
    assert report['client_split'] == 'centralized'
    assert report['aggregation'] == 'none'
    assert report['local_classifier'] is False


def test_centralized_rejects_legacy_fedavg_checkpoint():
    from fastreid.federated.resnet_training import _validate_resume
    checkpoint = {'round': 1, 'config': {}, 'random_state': None, 'numpy_state': None,
                  'torch_state': None, 'cuda_states': [], 'covariance': None}
    with pytest.raises(ValueError, match='method'):
        _validate_resume(checkpoint, {'METHOD': 'centralized'})


def test_existing_output_directory_creates_new_resnet_run(tmp_path, monkeypatch):
    import hashlib
    test_resnet_training_paths_save_valid_checkpoint(tmp_path, monkeypatch, 'centralized', 'baseline')
    first = tmp_path / 'out' / 'round_0002.pth'
    original_hash = hashlib.sha256(first.read_bytes()).hexdigest()
    test_resnet_training_paths_save_valid_checkpoint(tmp_path, monkeypatch, 'centralized', 'baseline')
    second = tmp_path / 'out__run02' / 'round_0002.pth'
    assert second.is_file()
    assert hashlib.sha256(first.read_bytes()).hexdigest() == original_hash
    checkpoint = torch.load(str(second), map_location='cpu')
    assert checkpoint['config']['OUTPUT'] == str(tmp_path / 'out__run02')


def test_resume_in_existing_output_preserves_previous_checkpoint(tmp_path, monkeypatch):
    import hashlib
    from fastreid.federated import resnet_training as training
    test_resnet_training_paths_save_valid_checkpoint(tmp_path, monkeypatch, 'fedavg', 'moon')
    original = tmp_path / 'out' / 'round_0002.pth'
    before = hashlib.sha256(original.read_bytes()).hexdigest()
    cfg = dict(torch.load(str(original), map_location='cpu')['config'])
    cfg['RESUME_CHECKPOINT'] = str(tmp_path / 'out' / 'round_0001.pth')
    training.train(cfg)
    resumed = tmp_path / 'out__run02' / 'round_0002.pth'
    assert resumed.is_file()
    assert hashlib.sha256(original.read_bytes()).hexdigest() == before
    assert torch.load(str(resumed), map_location='cpu')['config']['OUTPUT'] == str(resumed.parent)


def test_centralized_preserves_momentum_and_exact_resume(tmp_path, monkeypatch):
    from fastreid.federated import resnet_training as training
    groups = {cam: [('x', pid, cam) for pid in (1, 2) for _ in range(2)] for cam in (0, 2)}
    monkeypatch.setattr(training, 'load_splits', lambda *args: (groups, [], []))
    monkeypatch.setattr(training, 'Images', Samples)
    monkeypatch.setattr(training, 'Encoder', TinyEncoder)
    seen_momentum = []
    original_step = torch.optim.SGD.step
    def capture_step(optimizer, *args, **kwargs):
        seen_momentum.append(any('momentum_buffer' in state for state in optimizer.state.values()))
        return original_step(optimizer, *args, **kwargs)
    monkeypatch.setattr(torch.optim.SGD, 'step', capture_step)
    cfg = {'DATASET': 'agreidv2', 'DATA_ROOT': 'unused', 'PRETRAIN': 'unused',
           'DEVICE': 'cpu', 'SEED': 42, 'ROUNDS': 2, 'LOCAL_EPOCHS': 1,
           'BATCH_SIZE': 4, 'WORKERS': 0, 'LR': .005, 'SAVE_EVERY': 1,
           'SAVE_AFTER': 0, 'CLIENT_GROUPING': 'camera', 'NUM_INSTANCES': 2,
           'TRIPLET_MARGIN': .3, 'TRIPLET_WEIGHT': 1., 'METHOD': 'centralized',
           'BACKEND': 'torchvision_resnet50', 'OUTPUT': str(tmp_path / 'out')}
    training.train(cfg)
    first = torch.load(str(tmp_path / 'out' / 'round_0001.pth'), map_location='cpu')
    full = torch.load(str(tmp_path / 'out' / 'round_0002.pth'), map_location='cpu')
    assert seen_momentum[:4] == [False, True, True, True]
    assert first['optimizer_state']['state']
    assert all('momentum_buffer' in state for state in first['optimizer_state']['state'].values())
    resumed_cfg = dict(cfg, OUTPUT=str(tmp_path / 'resumed'),
                       RESUME_CHECKPOINT=str(tmp_path / 'out' / 'round_0001.pth'))
    training.train(resumed_cfg)
    resumed = torch.load(str(tmp_path / 'resumed' / 'round_0002.pth'), map_location='cpu')
    for key in full['model']:
        torch.testing.assert_allclose(full['model'][key], resumed['model'][key], rtol=0, atol=0)
    for key in full['heads']['central']:
        torch.testing.assert_allclose(full['heads']['central'][key], resumed['heads']['central'][key], rtol=0, atol=0)


def test_centralized_legacy_resume_rejects_missing_optimizer_state():
    from fastreid.federated.resnet_training import _validate_resume
    cfg = {'METHOD': 'centralized'}
    checkpoint = {'round': 1, 'config': cfg, 'random_state': None, 'numpy_state': None,
                  'torch_state': None, 'cuda_states': [], 'covariance': None}
    with pytest.raises(ValueError, match='optimizer'):
        _validate_resume(checkpoint, cfg)
