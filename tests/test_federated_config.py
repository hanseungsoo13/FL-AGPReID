"""Validate the existing common CLI before it creates files or models."""
import pytest
from fastreid.federated.config import validate_fastreid_settings


@pytest.fixture
def base():
    return {'DATASET': 'agreidv2', 'METHOD': 'fedavg', 'CLIENT_SPLIT': 'camera',
            'BATCH_SIZE': 4, 'INSTANCES': 2, 'ROUNDS': 2}


def test_valid_baseline_is_unchanged(base):
    assert validate_fastreid_settings(base) == base


@pytest.mark.parametrize('patch', [
    {'TRIPLET_WEIGHT': 1.0}, {'CLIENT_GROUPING': 'view'}, {'STOP_ROUND': 0},
    {'CAMERA_OBJECTIVE': 'dual_prototype', 'CLIENT_SPLIT': 'camera'},
    {'VIEW_SAM': 'fedsam', 'CLIENT_SPLIT': 'camera'},
    {'BATCH_SIZE': 3}, {'ROUNDS': 0},
])
def test_invalid_or_unconsumed_config_fails(base, patch):
    base.update(patch)
    with pytest.raises(ValueError):
        validate_fastreid_settings(base)


def test_view_prototype_is_supported(base):
    base.update({'CLIENT_SPLIT': 'view', 'CAMERA_OBJECTIVE': 'prototype', 'OBJECTIVE_WEIGHT': 1., 'OBJECTIVE_TEMPERATURE': .1})
    assert validate_fastreid_settings(base) == base


def test_view_dual_prototype_is_supported(base):
    base.update({'CLIENT_SPLIT': 'view', 'CAMERA_OBJECTIVE': 'dual_prototype', 'OBJECTIVE_WEIGHT': 1., 'OBJECTIVE_TEMPERATURE': .1})
    assert validate_fastreid_settings(base) == base


@pytest.mark.parametrize('patch', [
    {'OBJECTIVE_WEIGHT': 1.0},
    {'SAM_RHO': .05},
    {'CAMERAS': ['Cam0'], 'CLIENT_SPLIT': 'view'},
    {'DPS_ENABLED': True},
    {'AGGREGATION_WEIGHTING': 'equal', 'METHOD': 'local'},
    {'CAMERA_OBJECTIVE': 'fedrcl'},
    {'PERTURBATION': 'none', 'VIEW_ALPHA': 1.},
    {'LOCAL_BLOCKS': [1], 'CLIENT_SPLIT': 'camera'},
    {'CONFLICT_BETA': 2.},
])
def test_inactive_or_incomplete_options_fail(base, patch):
    base.update(patch)
    with pytest.raises(ValueError):
        validate_fastreid_settings(base)


@pytest.mark.parametrize('extra', [
    {'LOCAL_BLOCKS': [1]},
    {'CONFLICT_GROUP': 'early', 'CONFLICT_BETA': 2.},
])
def test_early_consistency_rejects_unverified_aggregation(base, extra):
    base.update({'DATASET': 'cargo', 'CLIENT_SPLIT': 'view',
                 'EARLY_BLOCK': 6, 'EARLY_WEIGHT': 1.})
    base.update(extra)
    with pytest.raises(ValueError):
        validate_fastreid_settings(base)
