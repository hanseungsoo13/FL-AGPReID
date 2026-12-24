"""Small CPU run against the historical MEDA-hosted FedAvg + Triplet path."""
import importlib.util
import json
import random
import runpy
import sys
import subprocess
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('method', ['fedavg', 'meda'])
def test_two_round_triplet_camera_fedavg_matches_legacy(tmp_path, monkeypatch, method):
    legacy_path = Path('/root/workplace/project/FL-AGReID/MEDA/agreid_meda.py')
    pretrained = Path('~/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth').expanduser()
    if not legacy_path.exists() or not pretrained.exists():
        pytest.skip('Legacy adapter or pretrained weights unavailable')
    root = tmp_path / 'data'
    for split in ('train_all', 'query', 'gallery'):
        (root / split / 'all').mkdir(parents=True)
    for camera in (0, 2):
        for pid in (1, 2):
            for index in (1, 2):
                image = Image.new('RGB', (32, 64), (camera * 20 + pid, index * 20, pid * 30))
                image.save(str(root / 'train_all' / 'all' / 'P{}T1A1C{}F{}.jpg'.format(pid, camera, index)))
    Image.new('RGB', (32, 64)).save(str(root / 'query' / 'all' / 'P90T1A1C0F1.jpg'))
    Image.new('RGB', (32, 64)).save(str(root / 'gallery' / 'all' / 'P90T1A1C2F1.jpg'))
    settings = {'DATASET': 'agreidv2', 'DATA_ROOT': str(root), 'PRETRAIN': str(pretrained),
                'DEVICE': 'cpu', 'SEED': 42, 'ROUNDS': 2, 'LOCAL_EPOCHS': 1,
                'BATCH_SIZE': 4, 'WORKERS': 0, 'LR': .005, 'SAVE_EVERY': 1,
                'SAVE_AFTER': 0, 'MAX_BATCHES': None, 'CLIENT_GROUPING': 'camera',
                'NUM_INSTANCES': 2, 'TRIPLET_MARGIN': .3, 'TRIPLET_WEIGHT': 1.0}
    legacy = _load('legacy_meda', legacy_path)
    new = _load('resnet_fedavg', Path('experiments/agreidv2_resnet50_fedavg_20261223/train_fedavg.py'))
    old_cfg = dict(settings, OUTPUT=str(tmp_path / 'old'), WARMUP_ROUNDS=1 if method == 'meda' else 2, AUGMENTATION_SCALE=1.)
    new_cfg = dict(settings, OUTPUT=str(tmp_path / 'new'), METHOD=method, BACKEND='torchvision_resnet50')
    if method == 'meda':
        new_cfg.update({'WARMUP_ROUNDS': 1, 'AUGMENTATION_SCALE': 1.})
    for name, module, config in [('legacy', legacy, old_cfg), ('new', new, new_cfg)]:
        config_path = tmp_path / (name + '.yml')
        config_path.write_text(yaml.safe_dump(config))
        if name == 'legacy':
            monkeypatch.setattr(sys, 'argv', [str(name), '--config', str(config_path)])
            module.main()
        else:
            monkeypatch.setattr(sys, 'argv', ['train_fl.py', '--config-file', str(config_path)])
            runpy.run_path('tools/train_fl.py', run_name='__main__')
        if name == 'legacy':
            old_rng = random.getstate()
            old_torch_rng = torch.get_rng_state().clone()
    old = torch.load(str(tmp_path / 'old' / 'round_0002.pth'), map_location='cpu')
    current = torch.load(str(tmp_path / 'new' / 'round_0002.pth'), map_location='cpu')
    assert old['round'] == current['round'] == 2
    if method == 'meda':
        torch.testing.assert_allclose(old['covariance'], current['covariance'], atol=0, rtol=0)
    assert random.getstate() == old_rng
    assert torch.equal(torch.get_rng_state(), old_torch_rng)
    if method in ('fedavg', 'meda'):
        resume_cfg = dict(new_cfg, OUTPUT=str(tmp_path / 'resumed'), RESUME_CHECKPOINT=str(tmp_path / 'old' / 'round_0001.pth'))
        resume_path = tmp_path / 'resume.yml'
        resume_path.write_text(yaml.safe_dump(resume_cfg))
        monkeypatch.setattr(sys, 'argv', ['train_fl.py', '--config-file', str(resume_path)])
        runpy.run_path('tools/train_fl.py', run_name='__main__')
        resumed = torch.load(str(tmp_path / 'resumed' / 'round_0002.pth'), map_location='cpu')
        for key in old['model']:
            torch.testing.assert_allclose(old['model'][key], resumed['model'][key], atol=0, rtol=0)
        if method == 'meda':
            torch.testing.assert_allclose(old['covariance'], resumed['covariance'], atol=0, rtol=0)
        else:
            assert resumed['covariance'] is None
        for client in old['heads']:
            for key in old['heads'][client]:
                torch.testing.assert_allclose(old['heads'][client][key], resumed['heads'][client][key], atol=0, rtol=0)
        assert 'random_state' in resumed and 'torch_state' in resumed
    for key in old['model']:
        torch.testing.assert_allclose(old['model'][key], current['model'][key], atol=0, rtol=0)
    for client in old['heads']:
        for key in old['heads'][client]:
            torch.testing.assert_allclose(old['heads'][client][key], current['heads'][client][key], atol=0, rtol=0)
    legacy_eval_path = legacy_path.parent / 'eval_agreid_meda.py'
    if legacy_eval_path.exists():
        old_eval_cfg = {'CHECKPOINT': str(tmp_path / 'old' / 'round_0002.pth'),
                        'OUTPUT': str(tmp_path / 'old-eval.json'), 'DEVICE': 'cpu',
                        'BATCH_SIZE': 4, 'WORKERS': 0}
        old_eval_path = tmp_path / 'old-eval.yml'
        old_eval_path.write_text(yaml.safe_dump(old_eval_cfg))
        subprocess.run([sys.executable, str(legacy_eval_path), '--config', str(old_eval_path)],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        new_eval_cfg = dict(old_eval_cfg, CHECKPOINT=str(tmp_path / 'new' / 'round_0002.pth'),
                            OUTPUT=str(tmp_path / 'new-eval.json'))
        new_eval_path = tmp_path / 'new-eval.yml'
        new_eval_path.write_text(yaml.safe_dump(new_eval_cfg))
        monkeypatch.setattr(sys, 'argv', ['eval_federated.py', '--config-file', str(new_eval_path)])
        runpy.run_path('tools/eval_federated.py', run_name='__main__')
        old_result = json.loads((tmp_path / 'old-eval.json').read_text())
        new_result = json.loads((tmp_path / 'new-eval.json').read_text())
        for key in ('overall', 'view_protocols', 'camera_pairs'):
            assert old_result[key] == new_result[key]


def test_resume_without_rng_fails(tmp_path):
    from fastreid.federated.resnet_training import restore_resume
    checkpoint = {'round': 1, 'config': {}, 'model': {}, 'heads': {}}
    with pytest.raises(ValueError, match='RNG'):
        restore_resume(checkpoint, {}, torch.device('cpu'))


def test_meda_schedule_cannot_resume_as_fedavg():
    from fastreid.federated.resnet_training import _validate_resume
    checkpoint = {'random_state': None, 'numpy_state': None, 'torch_state': None,
                  'cuda_states': [], 'covariance': None,
                  'config': {'ROUNDS': 2, 'WARMUP_ROUNDS': 1, 'AUGMENTATION_SCALE': 1.}}
    with pytest.raises(ValueError, match='MEDA schedule'):
        _validate_resume(checkpoint, {'ROUNDS': 2, 'METHOD': 'fedavg'})
