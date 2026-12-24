"""Describe the settings actually selected by each legacy-compatible backend."""


def fastreid_manifest(settings, cfg, perturbation='none', client_partition=None):
    model = cfg.MODEL
    backbone = getattr(model, 'BACKBONE', None)
    losses = getattr(model, 'LOSSES', None)
    loader = getattr(cfg, 'DATALOADER', None)
    solver = getattr(cfg, 'SOLVER', None)
    method = settings.get('METHOD')
    aggregation = ('partial' if settings.get('LOCAL_BLOCKS') else
                   'conflict' if settings.get('CONFLICT_GROUP') else method)
    return {'dataset': settings.get('DATASET'), 'backend': 'fastreid',
            'backbone': getattr(backbone, 'NAME', None),
            'losses': list(getattr(losses, 'NAME', ())),
            'objective': settings.get('CAMERA_OBJECTIVE', 'baseline'),
            'objective_weight': settings.get('OBJECTIVE_WEIGHT'),
            'early_weight': settings.get('EARLY_WEIGHT', 0),
            'perturbation': perturbation, 'view_weight': settings.get('VIEW_LAMBDA'),
            'sampler': getattr(loader, 'SAMPLER_TRAIN', None),
            'optimizer': getattr(solver, 'OPT', None), 'base_learning_rate': settings.get('LR'),
            'client_split': client_partition or settings.get('CLIENT_SPLIT', 'view'),
            'batch_size': settings.get('BATCH_SIZE'), 'instances': settings.get('INSTANCES'),
            'local_epochs': settings.get('LOCAL_EPOCHS'), 'aggregation': aggregation,
            'shared_parameters': 'backbone except local blocks' if settings.get('LOCAL_BLOCKS') else 'backbone',
            'local_classifier': True, 'sam': settings.get('VIEW_SAM', 'none')}


def resnet_manifest(settings):
    method = settings.get('METHOD', 'fedavg')
    triplet = settings.get('TRIPLET_WEIGHT', 0) > 0
    return {'dataset': settings.get('DATASET'), 'backend': 'torchvision_resnet50',
            'backbone': 'torchvision_resnet50_512',
            'losses': ['CrossEntropyLoss'] + (['BatchHardTripletLoss'] if triplet else []),
            'triplet_weight': settings.get('TRIPLET_WEIGHT', 0),
            'triplet_margin': settings.get('TRIPLET_MARGIN') if triplet else None,
            'sampler': 'IdentityBatchSampler' if triplet else 'RandomSampler',
            'optimizer': 'SGD(momentum=0.9, weight_decay=0.0005, nesterov=True)',
            'base_learning_rate': settings.get('LR'),
            'backbone_learning_rate': settings['LR'] * .1,
            'client_split': 'centralized' if method == 'centralized' else settings.get('CLIENT_GROUPING', 'camera'),
            'objective': settings.get('OBJECTIVE', 'baseline'),
            'objective_weight': settings.get('OBJECTIVE_WEIGHT'),
            'objective_temperature': settings.get('OBJECTIVE_TEMPERATURE'),
            'rcl_layers': settings.get('RCL_LAYERS'),
            'batch_size': settings.get('BATCH_SIZE'),
            'instances': settings.get('NUM_INSTANCES') if triplet else None,
            'local_epochs': settings.get('LOCAL_EPOCHS'),
            'aggregation': 'none' if method == 'centralized' else ('sample_then_covariance' if method == 'meda' else 'sample'),
            'warmup_rounds': settings.get('WARMUP_ROUNDS') if method == 'meda' else None,
            'shared_parameters': 'backbone and 512-dimensional bottleneck',
            'local_classifier': method != 'centralized'}
