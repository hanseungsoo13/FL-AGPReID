"""Reject configurations that the legacy CE-only ResNet trainer cannot honor."""
import pytest
from fastreid.federated.resnet50_fedavg import validate_legacy_settings


def test_legacy_camera_ce_config_is_accepted():
    validate_legacy_settings({'DATASET': 'agreidv2', 'CLIENT_GROUPING': 'camera',
                              'TRIPLET_WEIGHT': 0, 'METHOD': 'fedavg'})


@pytest.mark.parametrize('setting', [
    {'CLIENT_GROUPING': 'unknown'},
    {'TRIPLET_WEIGHT': 1.0},
    {'METHOD': 'meda'},
    {'VIEW_SAM': 'fedsam'},
    {'AGGREGATION_WEIGHTING': 'equal'},
    {'OBJECTIVE': 'prototype'},
    {'UNKNOWN_EXPERIMENT_SETTING': True},
])
def test_unsupported_settings_fail_before_training(setting):
    with pytest.raises(ValueError):
        validate_legacy_settings(setting)


def test_cli_rejects_unsupported_loss_before_creating_output(tmp_path, monkeypatch):
    import importlib.util
    import sys
    import yaml
    from pathlib import Path
    source = Path('experiments/agreidv2_resnet50_fedavg_20261223/train_fedavg.py')
    spec = importlib.util.spec_from_file_location('legacy_resnet_trainer', str(source))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = tmp_path / 'output'
    config = tmp_path / 'train.yml'
    config.write_text(yaml.safe_dump({'OUTPUT': str(output), 'TRIPLET_WEIGHT': 1.0}))
    monkeypatch.setattr(sys, 'argv', ['train_fedavg.py', '--config', str(config)])
    with pytest.raises(ValueError, match='TRIPLET_WEIGHT'):
        module.main()
    assert not output.exists()


def test_resnet_triplet_can_select_view_clients():
    validate_legacy_settings({'CLIENT_GROUPING': 'view', 'METHOD': 'fedavg',
                              'TRIPLET_WEIGHT': 1.0, 'TRIPLET_MARGIN': .3,
                              'NUM_INSTANCES': 2, 'BATCH_SIZE': 4})


@pytest.mark.parametrize('patch', [
    {'TRIPLET_WEIGHT': -1.0},
    {'TRIPLET_WEIGHT': 1.0, 'TRIPLET_MARGIN': .3, 'NUM_INSTANCES': 3, 'BATCH_SIZE': 4},
    {'TRIPLET_WEIGHT': 1.0, 'TRIPLET_MARGIN': -.1, 'NUM_INSTANCES': 2, 'BATCH_SIZE': 4},
])
def test_bad_triplet_settings_are_rejected(patch):
    with pytest.raises(ValueError):
        validate_legacy_settings(patch)


@pytest.mark.parametrize('setting', [
    {'SAVE_EVERY': 0}, {'SAVE_AFTER': -1}, {'ROUNDS': 0},
    {'TRIPLET_WEIGHT': float('nan')},
])
def test_invalid_schedule_and_loss_weight_fail_early(setting):
    with pytest.raises(ValueError):
        validate_legacy_settings(setting)
