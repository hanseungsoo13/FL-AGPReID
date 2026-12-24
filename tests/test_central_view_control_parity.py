"""The central view-control compatibility wrapper must preserve its old run."""
import importlib.util
import itertools
import subprocess
from types import SimpleNamespace
import torch

from tests.test_federated_training_parity import TinyDataset, TinyModel
import tools.train_centralized as current


def _execute(module, monkeypatch, output, pretrain, seen_formats):
    data = [('a{}'.format(i), i % 2, 0, 'Aerial') for i in range(4)]
    data += [('g{}'.format(i), i % 2, 2, 'Ground') for i in range(4)]
    monkeypatch.setattr(module, 'load_data', lambda settings: (data, [], []))
    monkeypatch.setattr(module, 'split_train_ids', lambda values, *args: (values, []))
    cfg = SimpleNamespace(MODEL=SimpleNamespace(BACKBONE=SimpleNamespace(INNER_SUB=True),
                           LOSSES=SimpleNamespace(CE=SimpleNamespace(VIEW_ID=False, VIEW_OREG=False))))
    monkeypatch.setattr(module, 'make_cfg', lambda *args: cfg)
    def dataset(items, transform, relabel, image_format=None):
        seen_formats.append(image_format)
        return TinyDataset(items, transform, relabel, image_format)
    monkeypatch.setattr(module, 'CommDataset', dataset)
    monkeypatch.setattr(module, 'build_transforms', lambda *args, **kwargs: None)
    monkeypatch.setattr(module, 'build_model', lambda cfg: TinyModel())
    monkeypatch.setattr(module, 'training_steps', lambda data, settings: 1)
    batch = {'images': torch.tensor([[1., 0.], [0., 1.], [2., 0.], [0., 2.]]),
             'targets': torch.tensor([0, 1, 0, 1]), 'camids': torch.zeros(4, dtype=torch.long)}
    monkeypatch.setattr(module, 'build_reid_train_loader', lambda *args, **kwargs: itertools.repeat(batch))
    monkeypatch.setattr(module, 'build_optimizer', lambda cfg, model, contiguous: (
        torch.optim.SGD(model.parameters(), lr=.1, momentum=.9), None))
    settings = {'SEED': 42, 'OUTPUT': str(output), 'PRETRAIN': str(pretrain),
                'DATASET': 'cp2108', 'VAL_FRACTION': 0, 'BATCH_SIZE': 4,
                'INSTANCES': 2, 'DEVICE': 'cpu', 'AMP': False, 'LOCAL_EPOCHS': 1,
                'ROUNDS': 2, 'STOP_ROUND': 1, 'LR': .1, 'WARMUP_FRACTION': .05}
    module.train(settings)
    return torch.load(str(output / 'checkpoint.pth'), map_location='cpu')


def test_central_cp2108_and_stop_round_match_legacy_adapter(monkeypatch, tmp_path):
    source = subprocess.check_output(['git', 'show', '3af2796:tools/train_centralized.py'], text=True)
    source = source.replace('dataset = CommDataset(data, build_transforms(cfg, is_train=True), relabel=True)',
                            "dataset = CommDataset(data, build_transforms(cfg, is_train=True), relabel=True, image_format='RGB' if s['DATASET'] == 'cp2108' else None)")
    source = source.replace("for round_no in range(start_round, s['ROUNDS']):", "for round_no in range(start_round, min(s['ROUNDS'], s['STOP_ROUND'])):")
    path = tmp_path / 'legacy_central.py'
    path.write_text(source)
    spec = importlib.util.spec_from_file_location('tools.legacy_central', str(path))
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    pretrain = tmp_path / 'pretrained.pth'
    pretrain.touch()
    formats = []
    old = _execute(legacy, monkeypatch, tmp_path / 'old', pretrain, formats)
    new = _execute(current, monkeypatch, tmp_path / 'new', pretrain, formats)
    assert old['round'] == new['round'] == 1
    assert formats == ['RGB', 'RGB']
    for key in old['clients']['Aerial']:
        torch.testing.assert_allclose(old['clients']['Aerial'][key], new['clients']['Aerial'][key], atol=0, rtol=0)
