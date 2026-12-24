"""The run manifest must describe settings actually consumed by each backend."""
from types import SimpleNamespace
import pytest
from fastreid.federated.report import fastreid_manifest, resnet_manifest


def test_fastreid_manifest_reports_actual_config_and_local_blocks():
    cfg = SimpleNamespace(MODEL=SimpleNamespace(
        BACKBONE=SimpleNamespace(NAME='build_vit_backbone'),
        LOSSES=SimpleNamespace(NAME=('CrossEntropyLoss', 'TripletLoss'))),
        DATALOADER=SimpleNamespace(SAMPLER_TRAIN='NaiveIdentitySampler'),
        SOLVER=SimpleNamespace(OPT='SGD'))
    settings = {'DATASET': 'cargo', 'METHOD': 'fedavg', 'CLIENT_SPLIT': 'view',
                'BATCH_SIZE': 64, 'INSTANCES': 4, 'LR': .008, 'LOCAL_EPOCHS': 1,
                'LOCAL_BLOCKS': [1, 2], 'CAMERA_OBJECTIVE': 'baseline'}
    report = fastreid_manifest(settings, cfg)
    assert report['backbone'] == 'build_vit_backbone'
    assert report['losses'] == ['CrossEntropyLoss', 'TripletLoss']
    assert report['sampler'] == 'NaiveIdentitySampler'
    assert report['optimizer'] == 'SGD'
    assert report['aggregation'] == 'partial'
    assert report['shared_parameters'] == 'backbone except local blocks'


def test_resnet_manifest_reports_triplet_and_meda():
    settings = {'DATASET': 'agreidv2', 'METHOD': 'meda', 'CLIENT_GROUPING': 'camera',
                'BATCH_SIZE': 32, 'NUM_INSTANCES': 4, 'LOCAL_EPOCHS': 1, 'LR': .05,
                'TRIPLET_WEIGHT': 1., 'TRIPLET_MARGIN': .3, 'WARMUP_ROUNDS': 150}
    report = resnet_manifest(settings)
    assert report['backbone'] == 'torchvision_resnet50_512'
    assert report['losses'] == ['CrossEntropyLoss', 'BatchHardTripletLoss']
    assert report['sampler'] == 'IdentityBatchSampler'
    assert report['aggregation'] == 'sample_then_covariance'
    assert report['local_classifier'] is True
    assert report['backbone_learning_rate'] == pytest.approx(.005)
