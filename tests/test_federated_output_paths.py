"""Existing outputs must never prevent a run or be overwritten."""
import json
from concurrent.futures import ThreadPoolExecutor
from fastreid.federated.output_paths import reserve_run_directory, write_unique_json


def test_existing_run_directories_are_preserved(tmp_path):
    original = tmp_path / 'run'
    original.mkdir()
    (original / 'checkpoint.pth').write_text('old checkpoint')
    first = reserve_run_directory(original)
    second = reserve_run_directory(original)
    assert first != second and first != original and second != original
    assert first.is_dir() and second.is_dir()
    assert (original / 'checkpoint.pth').read_text() == 'old checkpoint'


def test_concurrent_runs_get_distinct_directories(tmp_path):
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(lambda _: reserve_run_directory(tmp_path / 'run'), range(4)))
    assert len(set(paths)) == 4


def test_existing_evaluations_are_preserved(tmp_path):
    output = tmp_path / 'nested' / 'eval.json'
    first = write_unique_json(output, {'run': 1})
    second = write_unique_json(output, {'run': 2})
    assert first == output and first != second
    assert json.loads(first.read_text()) == {'run': 1}
    assert json.loads(second.read_text()) == {'run': 2}


def test_fastreid_evaluation_preserves_existing_result(tmp_path, monkeypatch):
    import torch
    from types import SimpleNamespace
    from tools import eval_camera_fl_fast as evaluate
    output = tmp_path / 'eval.json'
    output.write_text('existing result')
    monkeypatch.setattr(evaluate, 'load_data', lambda s: ([], [('q', 1, 0, 'Aerial')], [('g', 1, 2, 'Ground')]))
    monkeypatch.setattr(evaluate, 'make_cfg', lambda *args: None)
    monkeypatch.setattr(evaluate, 'build_model', lambda cfg: SimpleNamespace(backbone=SimpleNamespace(load_state_dict=lambda _: None), eval=lambda: None))
    monkeypatch.setattr(evaluate, 'extract', lambda *args: torch.tensor([[1.]]))
    monkeypatch.setattr(evaluate, 'compute', lambda *args: {'overall': {'mAP': .25}})
    checkpoint = {'settings': {'DATASET': 'agreidv2'}, 'global_backbone': {},
                  'clients': {'Cam0': {'heads.weight': torch.zeros(2, 1)}}}
    evaluate.evaluate('unused', str(output), checkpoint=checkpoint)
    assert output.read_text() == 'existing result'
    assert json.loads((tmp_path / 'eval__run02.json').read_text())['overall']['mAP'] == .25


def test_resnet_evaluation_preserves_existing_result(tmp_path, monkeypatch):
    import numpy as np
    from tools import eval_resnet50_fedavg as evaluate
    output = tmp_path / 'eval.json'
    output.write_text('existing result')
    class Model:
        def load_state_dict(self, *args, **kwargs): pass
        def to(self, *args): return self
        def eval(self): return self
    monkeypatch.setattr(evaluate, 'load_splits', lambda *args: ([], [('q', 1, 0)], [('g', 1, 2)]))
    monkeypatch.setattr(evaluate, 'Encoder', lambda *_: Model())
    monkeypatch.setattr(evaluate, 'extract', lambda *args: np.array([[1.]]))
    monkeypatch.setattr(evaluate, 'compute', lambda *args: {'overall': {'mAP': .5}})
    checkpoint = {'config': {'DATA_ROOT': 'unused', 'DATASET': 'agreidv2', 'PRETRAIN': 'unused'}, 'model': {}, 'round': 2}
    cfg = {'CHECKPOINT': 'unused', 'OUTPUT': str(output), 'DEVICE': 'cpu', 'BATCH_SIZE': 2, 'WORKERS': 0}
    evaluate.evaluate(cfg, checkpoint=checkpoint)
    assert output.read_text() == 'existing result'
    assert json.loads((tmp_path / 'eval__run02.json').read_text())['overall']['mAP'] == .5


def test_concurrent_evaluations_get_distinct_files(tmp_path):
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(lambda i: write_unique_json(tmp_path / 'eval.json', {'run': i}), range(4)))
    assert len(set(paths)) == 4
    assert {json.loads(path.read_text())['run'] for path in paths} == {0, 1, 2, 3}
