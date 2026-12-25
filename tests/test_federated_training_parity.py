"""Compare the current runner against the pre-refactor two-round training loop."""
import importlib.util
import itertools
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import fastreid.federated.training as current


def _legacy_wrapper(relative, module_name, tmp_path, monkeypatch):
    import sys
    source = subprocess.check_output(['git', 'show', '3af2796:' + relative], text=True)
    path = tmp_path / (module_name.replace('.', '_') + '.py')
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


class TinyDataset:
    def __init__(self, items, transform, relabel, image_format=None):
        self.pids = sorted({item[1] for item in items})
        self.pid_dict = {pid: i for i, pid in enumerate(self.pids)}
        self.num_classes = len(self.pids)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Linear(2, 2)
        self.heads = torch.nn.Linear(2, 2)
        self.device = torch.device('cpu')
        self.pixel_mean = torch.zeros(2)
        self.pixel_std = torch.ones(2)

    def forward(self, batch):
        return {'ce': torch.nn.functional.cross_entropy(self.heads(self.backbone(batch['images'])), batch['targets'])}


def _execute(module, monkeypatch, output, pretrain, overrides=None, model_factory=TinyModel, train_kwargs=None):
    data = [('a{}'.format(i), i % 2, 0, 'Aerial') for i in range(4)]
    data += [('g{}'.format(i), i % 2, 2, 'Ground') for i in range(4)]
    monkeypatch.setattr(module, 'load_data', lambda settings: (data, [], []))
    monkeypatch.setattr(module, 'split_train_ids', lambda data, *args: (data, []))
    monkeypatch.setattr(module, 'make_cfg', lambda *args: SimpleNamespace(
        MODEL=SimpleNamespace(BACKBONE=SimpleNamespace(PRETRAIN=False, FEAT_DIM=2))))
    monkeypatch.setattr(module, 'CommDataset', TinyDataset)
    monkeypatch.setattr(module, 'build_transforms', lambda *args, **kwargs: None)
    monkeypatch.setattr(module, 'build_model', lambda cfg: model_factory())
    batch = {'images': torch.tensor([[1., 0.], [0., 1.], [2., 0.], [0., 2.]]),
             'targets': torch.tensor([0, 1, 0, 1]), 'camids': torch.zeros(4, dtype=torch.long),
             'img_paths': ['a', 'b', 'c', 'd'], 'viewids': ['Aerial', 'Ground', 'Aerial', 'Ground']}
    monkeypatch.setattr(module, 'build_reid_train_loader', lambda *args, **kwargs: itertools.repeat(batch))
    monkeypatch.setattr(module, 'DataLoader', lambda *args, **kwargs: [batch])
    monkeypatch.setattr(module, 'build_optimizer', lambda cfg, model, contiguous: (
        torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9), None))
    monkeypatch.setattr(module, 'batch_performance', lambda model, batch: {'mAP': float(torch.sigmoid(model.backbone.weight.sum()).item()), 'accuracy': 0.5})
    settings = {'CHECKPOINT_PERIOD': 1, 'SEED': 42, 'OUTPUT': str(output),
                'PRETRAIN': str(pretrain), 'DATASET': 'agreidv2', 'VAL_FRACTION': 0,
                'METHOD': 'fedavg', 'CLIENT_SPLIT': 'camera', 'BATCH_SIZE': 4,
                'INSTANCES': 2, 'DEVICE': 'cpu', 'WORKERS': 0, 'AMP': False,
                'LOCAL_EPOCHS': 1, 'ROUNDS': 2, 'LR': .1, 'WARMUP_FRACTION': .05}
    settings.update(overrides or {})
    module.train(settings, **(train_kwargs or {}))
    return torch.load(str(output / 'checkpoint.pth'), map_location='cpu')


def test_two_round_camera_fedavg_matches_pre_refactor(monkeypatch, tmp_path):
    try:
        legacy_source = subprocess.check_output(
            ['git', 'show', '3af2796:fastreid/federated/training.py'], text=True)
    except subprocess.CalledProcessError:
        pytest.skip('Baseline commit not present in this checkout')
    path = tmp_path / 'legacy_training.py'
    path.write_text(legacy_source)
    spec = importlib.util.spec_from_file_location('fastreid.federated.legacy_training', str(path))
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    weights = tmp_path / 'pretrained.pth'
    weights.touch()
    old = _execute(legacy, monkeypatch, tmp_path / 'legacy', weights)
    new = _execute(current, monkeypatch, tmp_path / 'refactored', weights)
    assert old['round'] == new['round'] == 2
    assert old['sizes'] == new['sizes'] == {'Cam0': 4, 'Cam2': 4}
    assert old['train_ids'] == new['train_ids'] == [0, 1]
    for key in old['global_backbone']:
        torch.testing.assert_allclose(old['global_backbone'][key], new['global_backbone'][key], rtol=0, atol=0)
    for name in old['clients']:
        for key in old['clients'][name]:
            torch.testing.assert_allclose(old['clients'][name][key], new['clients'][name][key], rtol=0, atol=0)


def test_stop_round_does_not_change_total_training_horizon(monkeypatch, tmp_path):
    weights = tmp_path / 'pretrained.pth'
    weights.touch()
    result = _execute(current, monkeypatch, tmp_path / 'stopped', weights, {'STOP_ROUND': 1})
    assert result['round'] == 1
    assert result['settings']['ROUNDS'] == 2


@pytest.mark.parametrize('objective', ['prototype', 'dual_prototype'])
def test_view_prototype_matches_legacy_adapter(monkeypatch, tmp_path, objective):
    adapter = _legacy_wrapper('experiments/view_methods_20261220/view_trainer.py', 'experiments.view_methods_20261220.view_trainer', tmp_path, monkeypatch)
    adapt_source = adapter.adapt_source
    original = subprocess.check_output(['git', 'show', '3af2796:fastreid/federated/training.py'], text=True)
    path = tmp_path / 'legacy_view.py'
    path.write_text(adapt_source(original))
    spec = importlib.util.spec_from_file_location('fastreid.federated.legacy_view', str(path))
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    weights = tmp_path / 'pretrained.pth'
    weights.touch()
    options = {'CLIENT_SPLIT': 'view', 'CAMERA_OBJECTIVE': objective,
               'OBJECTIVE_TEMPERATURE': .1, 'OBJECTIVE_WEIGHT': 1., 'STOP_ROUND': 1}
    old = _execute(legacy, monkeypatch, tmp_path / 'old-view', weights, options)
    new = _execute(current, monkeypatch, tmp_path / 'new-view', weights, options)
    assert old['round'] == new['round'] == 1
    for key in old['global_backbone']:
        torch.testing.assert_allclose(old['global_backbone'][key], new['global_backbone'][key], rtol=0, atol=0)
    for client in old['clients']:
        for key in old['clients'][client]:
            torch.testing.assert_allclose(old['clients'][client][key], new['clients'][client][key], rtol=0, atol=0)


class TinyBlocks(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)])

    def forward(self, value):
        for block in self.blocks:
            value = block(value)
        return value


class TinyBlockModel(TinyModel):
    def __init__(self):
        super().__init__()
        self.backbone = TinyBlocks()


def test_partial_fedavg_matches_legacy_adapter(monkeypatch, tmp_path):
    adapter = _legacy_wrapper('experiments/partial_fedavg_20261222/train_partial_fedavg.py', 'legacy_partial_wrapper', tmp_path, monkeypatch)
    adapt_source = adapter.adapt_source
    from fastreid.federated.partial_aggregation import compose_client_backbone, aggregate_shared_backbone
    original = subprocess.check_output(['git', 'show', '3af2796:fastreid/federated/training.py'], text=True)
    path = tmp_path / 'legacy_partial.py'
    path.write_text(adapt_source(original))
    spec = importlib.util.spec_from_file_location('fastreid.federated.legacy_partial', str(path))
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    legacy.compose_client_backbone = compose_client_backbone
    legacy.aggregate_shared_backbone = aggregate_shared_backbone
    weights = tmp_path / 'pretrained.pth'
    weights.touch()
    options = {'CLIENT_SPLIT': 'view', 'LOCAL_BLOCKS': [1], 'CAMERA_OBJECTIVE': 'baseline'}
    old = _execute(legacy, monkeypatch, tmp_path / 'old-partial', weights, options, TinyBlockModel)
    new = _execute(current, monkeypatch, tmp_path / 'new-partial', weights, options, TinyBlockModel)
    for key in old['global_backbone']:
        torch.testing.assert_allclose(old['global_backbone'][key], new['global_backbone'][key], rtol=0, atol=0)
    for client in old['clients']:
        for key in old['clients'][client]:
            torch.testing.assert_allclose(old['clients'][client][key], new['clients'][client][key], rtol=0, atol=0)


def test_conflict_fedavg_matches_legacy_adapter(monkeypatch, tmp_path):
    from experiments.layer_conflict_20261221.train_layer_conflict import conflict_aggregate
    original = subprocess.check_output(['git', 'show', '3af2796:fastreid/federated/training.py'], text=True)
    target = "global_backbone = weighted_average(backs, fedavg_weights([sizes[n] for n in clients], aggregation_weighting))"
    replacement = "global_backbone, conflict_info = conflict_aggregate(global_backbone, backs, fedavg_weights([sizes[n] for n in clients], aggregation_weighting), s['CONFLICT_GROUP'], s['CONFLICT_BETA'], s.get('INTERVENTION_COMPONENT', 'conflict'))"
    assert original.count(target) == 1
    path = tmp_path / 'legacy_conflict.py'
    path.write_text(original.replace(target, replacement))
    spec = importlib.util.spec_from_file_location('fastreid.federated.legacy_conflict', str(path))
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    legacy.conflict_aggregate = conflict_aggregate
    weights = tmp_path / 'pretrained.pth'
    weights.touch()
    options = {'CLIENT_SPLIT': 'view', 'CONFLICT_GROUP': 'early', 'CONFLICT_BETA': 2.,
               'INTERVENTION_COMPONENT': 'agree', 'CAMERA_OBJECTIVE': 'baseline'}
    old = _execute(legacy, monkeypatch, tmp_path / 'old-conflict', weights, options, TinyBlockModel)
    new = _execute(current, monkeypatch, tmp_path / 'new-conflict', weights, options, TinyBlockModel)
    for key in old['global_backbone']:
        torch.testing.assert_allclose(old['global_backbone'][key], new['global_backbone'][key], rtol=0, atol=0)
    for client in old['clients']:
        for key in old['clients'][client]:
            torch.testing.assert_allclose(old['clients'][client][key], new['clients'][client][key], rtol=0, atol=0)


class TinyPatchEmbed(torch.nn.Module):
    def forward(self, images):
        return images.unsqueeze(1)


class TinyPatchBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cam_num = 0
        self.patch_embed = TinyPatchEmbed()
        self.cls_token = torch.nn.Parameter(torch.tensor([[[.1, .2]]]))
        self.pos_embed = torch.nn.Parameter(torch.zeros(1, 2, 2))
        self.pos_drop = torch.nn.Identity()
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(6)])

    def forward(self, images):
        tokens = self.patch_embed(images)
        tokens = torch.cat((self.cls_token.expand(len(images), -1, -1), tokens), dim=1)
        tokens = self.pos_drop(tokens + self.pos_embed)
        for block in self.blocks:
            tokens = torch.tanh(block(tokens))
        return tokens[:, 0]


class TinyPatchModel(TinyModel):
    def __init__(self):
        super().__init__()
        self.backbone = TinyPatchBackbone()


@pytest.mark.parametrize('objective', ['baseline', 'prototype'])
def test_early_consistency_matches_legacy_adapter(monkeypatch, tmp_path, objective):
    adapter = _legacy_wrapper('experiments/early_consistency_20261222/train_early_consistency.py', 'legacy_early_wrapper', tmp_path, monkeypatch)
    adapt_source, early_patch_tokens, patch_consistency_loss = adapter.adapt_source, adapter.early_patch_tokens, adapter.patch_consistency_loss
    original = subprocess.check_output(['git', 'show', '3af2796:fastreid/federated/training.py'], text=True)
    path = tmp_path / 'legacy_early.py'
    path.write_text(adapt_source(original))
    spec = importlib.util.spec_from_file_location('fastreid.federated.legacy_early', str(path))
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    legacy.early_patch_tokens = early_patch_tokens
    legacy.patch_consistency_loss = patch_consistency_loss
    weights = tmp_path / 'pretrained.pth'
    weights.touch()
    options = {'DATASET': 'cargo', 'CLIENT_SPLIT': 'view', 'LOCAL_EPOCHS': 2,
               'EARLY_BLOCK': 6, 'EARLY_WEIGHT': 1., 'CAMERA_OBJECTIVE': objective,
               'OBJECTIVE_WEIGHT': 1., 'OBJECTIVE_TEMPERATURE': .1}
    old = _execute(legacy, monkeypatch, tmp_path / 'old-early', weights, options, TinyPatchModel)
    new = _execute(current, monkeypatch, tmp_path / 'new-early', weights, options, TinyPatchModel)
    for key in old['global_backbone']:
        torch.testing.assert_allclose(old['global_backbone'][key], new['global_backbone'][key], rtol=0, atol=0)
    for client in old['clients']:
        for key in old['clients'][client]:
            torch.testing.assert_allclose(old['clients'][client][key], new['clients'][client][key], rtol=0, atol=0)


def test_mixed_view_partition_matches_legacy_adapter(monkeypatch, tmp_path):
    from experiments.view_control_20261220.mixed_split import mixed_clients
    original = subprocess.check_output(['git', 'show', '3af2796:fastreid/federated/training.py'], text=True)
    target = "clients = {v: [x for x in data if x[3] == v] for v in ('Aerial', 'Ground')}"
    replacement = "clients, audit = mixed_clients(data, s['SEED']); print('MIXED_AUDIT='+json.dumps(audit, sort_keys=True), flush=True); Path(s['AUDIT_PATH']).write_text(json.dumps(audit, indent=2))"
    assert original.count(target) == 1
    path = tmp_path / 'legacy_mixed.py'
    path.write_text(original.replace(target, replacement))
    spec = importlib.util.spec_from_file_location('fastreid.federated.legacy_mixed', str(path))
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    legacy.mixed_clients = mixed_clients
    weights = tmp_path / 'pretrained.pth'
    weights.touch()
    options = {'CLIENT_SPLIT': 'view', 'AUDIT_PATH': str(tmp_path / 'audit.json')}
    old = _execute(legacy, monkeypatch, tmp_path / 'old-mixed', weights, options)
    new = _execute(current, monkeypatch, tmp_path / 'new-mixed', weights, options, train_kwargs={'client_partition': 'mixed_view'})
    for key in old['global_backbone']:
        torch.testing.assert_allclose(old['global_backbone'][key], new['global_backbone'][key], rtol=0, atol=0)
    for client in old['clients']:
        for key in old['clients'][client]:
            torch.testing.assert_allclose(old['clients'][client][key], new['clients'][client][key], rtol=0, atol=0)


@pytest.mark.parametrize('variant', ['global_local_feature', 'cross_model_feature',
                                      'cross_model_norm_matched', 'prototype_global_local'])
def test_feature_perturbations_match_legacy_adapter(monkeypatch, tmp_path, variant):
    import functools
    _legacy_wrapper('experiments/view_methods_20261220/view_trainer.py', 'experiments.view_methods_20261220.view_trainer', tmp_path, monkeypatch)
    gl = _legacy_wrapper('experiments/global_local_feature_20261222/train_global_local_feature.py', 'experiments.global_local_feature_20261222.train_global_local_feature', tmp_path, monkeypatch)
    cross = _legacy_wrapper('experiments/cross_model_feature_20261222/train_cross_model_feature.py', 'experiments.cross_model_feature_20261222.train_cross_model_feature', tmp_path, monkeypatch)
    matched = _legacy_wrapper('experiments/cross_model_norm_matched_20261223/train_norm_matched.py', 'experiments.cross_model_norm_matched_20261223.train_norm_matched', tmp_path, monkeypatch)
    proto = _legacy_wrapper('experiments/prototype_global_local_20261223/train_prototype_global_local.py', 'experiments.prototype_global_local_20261223.train_prototype_global_local', tmp_path, monkeypatch)
    original = subprocess.check_output(['git', 'show', '3af2796:fastreid/federated/training.py'], text=True)
    if variant == 'prototype_global_local':
        source = proto.build_source(original)
    elif variant in ('cross_model_feature', 'cross_model_norm_matched'):
        source = cross.build_cross_source(original)
    else:
        source = gl.build_source(original)
    path = tmp_path / 'legacy_feature.py'
    path.write_text(source)
    spec = importlib.util.spec_from_file_location('fastreid.federated.legacy_feature', str(path))
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    legacy.make_feature_teachers = gl.make_teachers
    legacy.make_cross_teachers = matched.make_matched_teachers if variant == 'cross_model_norm_matched' else cross.make_cross_teachers
    legacy.feature_shift = functools.partial(matched.matched_feature_shift, eps=1e-12) if variant == 'cross_model_norm_matched' else gl.feature_shift
    legacy.feature_perturbed_triplet = gl.perturbed_triplet
    weights = tmp_path / 'pretrained.pth'
    weights.touch()
    objective = 'prototype' if variant == 'prototype_global_local' else 'baseline'
    options = {'CLIENT_SPLIT': 'view', 'CAMERA_OBJECTIVE': objective, 'STOP_ROUND': 2,
               'VIEW_ALPHA': 1., 'VIEW_LAMBDA': 1., 'OBJECTIVE_TEMPERATURE': .1,
               'OBJECTIVE_WEIGHT': 1., 'PERTURBATION': variant}
    old = _execute(legacy, monkeypatch, tmp_path / 'old-feature', weights, options)
    new = _execute(current, monkeypatch, tmp_path / 'new-feature', weights, options)
    for key in old['global_backbone']:
        torch.testing.assert_allclose(old['global_backbone'][key], new['global_backbone'][key], rtol=0, atol=0)
    for client in old['clients']:
        for key in old['clients'][client]:
            torch.testing.assert_allclose(old['clients'][client][key], new['clients'][client][key], rtol=0, atol=0)


def _legacy_perturbation_source(filename, original, adapter):
    import ast
    source = adapter.adapt_source(original)
    script = subprocess.check_output(['git', 'show', '3af2796:' + filename], text=True)
    tree = ast.parse(script)
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    for node in main.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == 'replace_once':
            old = ast.literal_eval(node.value.args[1])
            new = ast.literal_eval(node.value.args[2])
            assert source.count(old) == 1
            source = source.replace(old, new, 1)
    return source


@pytest.mark.parametrize('variant', ['oracle_view', 'mean_view', 'global_local_prototype'])
def test_prototype_direction_perturbations_match_legacy(monkeypatch, tmp_path, variant):
    view_adapter = _legacy_wrapper('experiments/view_methods_20261220/view_trainer.py', 'experiments.view_methods_20261220.view_trainer', tmp_path, monkeypatch)
    oracle = _legacy_wrapper('experiments/oracle_view_perturbation_20261221/train_oracle_view.py', 'experiments.oracle_view_perturbation_20261221.train_oracle_view', tmp_path, monkeypatch)
    mean = _legacy_wrapper('experiments/mean_view_perturbation_20261222/train_mean_view.py', 'experiments.mean_view_perturbation_20261222.train_mean_view', tmp_path, monkeypatch)
    gl = _legacy_wrapper('experiments/global_local_perturbation_20261222/train_global_local.py', 'experiments.global_local_perturbation_20261222.train_global_local', tmp_path, monkeypatch)
    from fastreid.federated import direction_perturbation as common
    original = subprocess.check_output(['git', 'show', '3af2796:fastreid/federated/training.py'], text=True)
    adapter = 'experiments/global_local_perturbation_20261222/train_global_local.py' if variant == 'global_local_prototype' else 'experiments/oracle_view_perturbation_20261221/train_oracle_view.py'
    path = tmp_path / 'legacy_direction.py'
    path.write_text(_legacy_perturbation_source(adapter, original, view_adapter))
    spec = importlib.util.spec_from_file_location('fastreid.federated.legacy_direction', str(path))
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    legacy.directions_for_round = gl.directions_for_round if variant == 'global_local_prototype' else (mean.mean_directions if variant == 'mean_view' else oracle.directions_for_round)
    legacy.perturb_triplet = oracle.perturb_triplet
    legacy.perturbed_triplet = gl.perturbed_triplet
    direction_batch = {'images': torch.tensor([[1., 0.], [0., 1.], [2., 0.], [0., 2.]]),
                       'targets': torch.tensor([0, 1, 0, 1]), 'camids': torch.zeros(4, dtype=torch.long),
                       'img_paths': ['a', 'b', 'c', 'd'], 'viewids': ['Aerial', 'Ground', 'Aerial', 'Ground']}
    for module in (oracle, mean, gl, common):
        monkeypatch.setattr(module, 'CommDataset', TinyDataset)
        monkeypatch.setattr(module, 'build_transforms', lambda *args, **kwargs: None)
        monkeypatch.setattr(module, 'DataLoader', lambda *args, **kwargs: [direction_batch])
        monkeypatch.setattr(module, 'build_model', lambda *args: TinyModel())
        monkeypatch.setattr(module, 'make_cfg', lambda *args: SimpleNamespace(MODEL=SimpleNamespace(BACKBONE=SimpleNamespace(PRETRAIN=False, FEAT_DIM=2))))
    weights = tmp_path / 'pretrained.pth'
    weights.touch()
    options = {'DATASET': 'cargo', 'CLIENT_SPLIT': 'view', 'CAMERA_OBJECTIVE': 'baseline',
               'STOP_ROUND': 2, 'VIEW_ALPHA': 1., 'VIEW_LAMBDA': 1., 'PERTURBATION': variant}
    old = _execute(legacy, monkeypatch, tmp_path / 'old-direction', weights, options)
    new = _execute(current, monkeypatch, tmp_path / 'new-direction', weights, options)
    for key in old['global_backbone']:
        torch.testing.assert_allclose(old['global_backbone'][key], new['global_backbone'][key], rtol=0, atol=0)
    for client in old['clients']:
        for key in old['clients'][client]:
            torch.testing.assert_allclose(old['clients'][client][key], new['clients'][client][key], rtol=0, atol=0)


@pytest.mark.parametrize('variant', ['moon', 'fedrcl', 'fedsam', 'fedlesam', 'fedsupwa', 'fedsupwa_full'])
def test_existing_methods_match_pre_refactor(monkeypatch, tmp_path, variant):
    original = subprocess.check_output(['git', 'show', '3af2796:fastreid/federated/training.py'], text=True)
    path = tmp_path / 'legacy_method.py'
    path.write_text(original)
    spec = importlib.util.spec_from_file_location('fastreid.federated.legacy_method', str(path))
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    weights = tmp_path / 'pretrained.pth'
    weights.touch()
    options = {}
    factory = TinyModel
    if variant == 'moon':
        options.update({'CAMERA_OBJECTIVE': 'moon', 'OBJECTIVE_WEIGHT': 1., 'OBJECTIVE_TEMPERATURE': .5})
    elif variant == 'fedrcl':
        options.update({'CAMERA_OBJECTIVE': 'fedrcl', 'OBJECTIVE_WEIGHT': 1.,
                        'OBJECTIVE_TEMPERATURE': .1, 'RCL_BLOCKS': [1, 6],
                        'RCL_THRESHOLD': .5, 'RCL_BETA': .5})
        factory = TinyPatchModel
    elif variant in ('fedsam', 'fedlesam'):
        options.update({'CLIENT_SPLIT': 'view', 'VIEW_SAM': variant, 'SAM_RHO': .05})
    else:
        options.update({'CLIENT_SPLIT': 'view', 'METHOD': 'fedsupwa',
                        'DPS_ENABLED': variant == 'fedsupwa_full', 'DWA_ENABLED': variant == 'fedsupwa_full',
                        'ANALYZE_DPS': variant == 'fedsupwa_full'})
    old = _execute(legacy, monkeypatch, tmp_path / 'old-method', weights, options, factory)
    new = _execute(current, monkeypatch, tmp_path / 'new-method', weights, options, factory)
    for key in old['global_backbone']:
        torch.testing.assert_allclose(old['global_backbone'][key], new['global_backbone'][key], rtol=0, atol=0)
    for client in old['clients']:
        for key in old['clients'][client]:
            torch.testing.assert_allclose(old['clients'][client][key], new['clients'][client][key], rtol=0, atol=0)


def test_existing_output_directory_creates_new_fastreid_run(monkeypatch, tmp_path):
    import hashlib
    weights = tmp_path / 'pretrained.pth'
    weights.touch()
    output = tmp_path / 'old-run'
    _execute(current, monkeypatch, output, weights)
    original = output / 'checkpoint.pth'
    old_hash = hashlib.sha256(original.read_bytes()).hexdigest()
    _execute(current, monkeypatch, output, weights)
    newer = tmp_path / 'old-run__run02' / 'checkpoint.pth'
    assert newer.is_file()
    assert hashlib.sha256(original.read_bytes()).hexdigest() == old_hash
    assert torch.load(str(newer), map_location='cpu')['settings']['OUTPUT'] == str(newer.parent)
