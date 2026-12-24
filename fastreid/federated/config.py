"""Early validation for the legacy FastReID federated training entry point."""
import math


FASTREID_KEYS = frozenset('''
    BACKEND CLIENT_PARTITION AUDIT_PATH DATASET DATA_ROOT VDT_CONFIG PRETRAIN OUTPUT DEVICE SEED METHOD CLIENT_SPLIT
    ROUNDS LOCAL_EPOCHS BATCH_SIZE INSTANCES WORKERS LR WARMUP_FRACTION
    VAL_FRACTION TOY_IDS AMP AGGREGATION_WEIGHTING SAVE_ROUND_CHECKPOINTS
    ROUND_CHECKPOINT_PERIOD CHECKPOINT_PERIOD CAMERAS CAMERA_OBJECTIVE
    OBJECTIVE_TEMPERATURE OBJECTIVE_WEIGHT RCL_BETA RCL_BLOCKS RCL_THRESHOLD
    VIEW_SAM SAM_RHO ORACLE_IDENTITIES ORACLE_IMAGES_PER_VIEW RESUME_CHECKPOINT
    PERTURBATION VIEW_ALPHA VIEW_LAMBDA NORM_EPS STOP_ROUND EARLY_BLOCK EARLY_WEIGHT LOCAL_BLOCKS CONFLICT_GROUP CONFLICT_BETA INTERVENTION_COMPONENT CROSS_VIEW_EVAL_PERIOD DPS_ENABLED DPS_EPSILON DWA_ENABLED ANALYZE_DPS
'''.split())


def validate_fastreid_settings(settings):
    """Reject configuration this entry point cannot consume before training."""
    if not isinstance(settings, dict):
        raise ValueError('Expected a mapping of federated settings')
    unknown = set(settings) - FASTREID_KEYS
    if unknown:
        raise ValueError('Unsupported federated settings: {}'.format(sorted(unknown)))
    if settings.get('BACKEND', 'fastreid') != 'fastreid':
        raise ValueError('Unsupported FastReID BACKEND')
    dataset = settings.get('DATASET')
    method = settings.get('METHOD')
    split = settings.get('CLIENT_SPLIT', 'view')
    objective = settings.get('CAMERA_OBJECTIVE', 'baseline')
    sam = settings.get('VIEW_SAM', 'none')
    if dataset not in ('cargo', 'agreidv2', 'cp2108'):
        raise ValueError('Unsupported DATASET')
    if method not in ('fedavg', 'local', 'fedsupwa'):
        raise ValueError('Unsupported METHOD')
    if split not in ('camera', 'view') or (split == 'camera' and method == 'fedsupwa'):
        raise ValueError('Unsupported CLIENT_SPLIT and METHOD combination')
    partition = settings.get('CLIENT_PARTITION', 'view')
    if partition not in ('view', 'mixed_view') or (partition == 'mixed_view' and (split != 'view' or not settings.get('AUDIT_PATH'))):
        raise ValueError('Invalid CLIENT_PARTITION or missing AUDIT_PATH')
    if partition != 'mixed_view' and 'AUDIT_PATH' in settings:
        raise ValueError('AUDIT_PATH requires mixed_view partition')
    if objective not in ('baseline', 'moon', 'prototype', 'dual_prototype', 'fedrcl'):
        raise ValueError('Unsupported CAMERA_OBJECTIVE in this entry point')
    if objective != 'baseline' and method != 'fedavg':
        raise ValueError('This objective requires FedAvg')
    if objective == 'dual_prototype' and split != 'view':
        raise ValueError('Dual prototype requires view clients')
    if split != 'camera' and settings.get('CAMERAS'):
        raise ValueError('CAMERAS requires camera clients')
    if objective == 'baseline' and any(k in settings for k in ('OBJECTIVE_WEIGHT', 'OBJECTIVE_TEMPERATURE', 'RCL_BETA', 'RCL_BLOCKS', 'RCL_THRESHOLD')):
        raise ValueError('Objective settings require a non-baseline objective')
    if objective != 'baseline':
        weight = settings.get('OBJECTIVE_WEIGHT')
        temp = settings.get('OBJECTIVE_TEMPERATURE')
        if not isinstance(weight, (int, float)) or not math.isfinite(weight) or not isinstance(temp, (int, float)) or not math.isfinite(temp) or temp <= 0:
            raise ValueError('Objective requires finite weight and positive temperature')
    if objective == 'fedrcl' and any(k not in settings for k in ('RCL_BETA', 'RCL_BLOCKS', 'RCL_THRESHOLD')):
        raise ValueError('FedRCL requires RCL_BETA, RCL_BLOCKS, and RCL_THRESHOLD')
    if objective != 'fedrcl' and any(k in settings for k in ('RCL_BETA', 'RCL_BLOCKS', 'RCL_THRESHOLD')):
        raise ValueError('RCL settings require FedRCL')
    if sam == 'none' and 'SAM_RHO' in settings:
        raise ValueError('SAM_RHO requires VIEW_SAM')
    if sam != 'oracle' and any(k in settings for k in ('ORACLE_IDENTITIES', 'ORACLE_IMAGES_PER_VIEW')):
        raise ValueError('Oracle settings require oracle VIEW_SAM')
    weighting = settings.get('AGGREGATION_WEIGHTING', 'samples')
    if weighting not in ('samples', 'equal') or (weighting != 'samples' and method != 'fedavg'):
        raise ValueError('Unsupported AGGREGATION_WEIGHTING')
    if method != 'fedsupwa' and any(settings.get(k, False) for k in ('DPS_ENABLED', 'DWA_ENABLED', 'ANALYZE_DPS')):
        raise ValueError('DPS and DWA require FedSupWA')
    if sam not in ('none', 'fedsam', 'fedlesam', 'oracle'):
        raise ValueError('Unsupported VIEW_SAM')
    if sam != 'none' and (method != 'fedavg' or split != 'view' or objective != 'baseline'):
        raise ValueError('VIEW_SAM requires baseline view FedAvg')
    batch, instances = settings.get('BATCH_SIZE', 0), settings.get('INSTANCES', 0)
    if not isinstance(batch, int) or not isinstance(instances, int) or instances < 1 or batch < 2 * instances or batch % instances:
        raise ValueError('Invalid BATCH_SIZE and INSTANCES')
    if not isinstance(settings.get('ROUNDS'), int) or settings['ROUNDS'] < 1:
        raise ValueError('ROUNDS must be positive')
    early_weight = settings.get('EARLY_WEIGHT', 0)
    if not isinstance(early_weight, (int, float)) or not math.isfinite(early_weight) or early_weight < 0:
        raise ValueError('EARLY_WEIGHT must be finite and nonnegative')
    if early_weight > 0 and (settings.get('EARLY_BLOCK') != 6 or dataset != 'cargo' or split != 'view' or method != 'fedavg' or objective not in ('baseline', 'prototype') or sam != 'none' or settings.get('LOCAL_BLOCKS') or settings.get('CONFLICT_GROUP')):
        raise ValueError('Early consistency requires CARGO view FedAvg at block 6')
    perturbation = settings.get('PERTURBATION', 'none')
    feature_modes = ('global_local_feature', 'cross_model_feature', 'cross_model_norm_matched', 'prototype_global_local')
    direction_modes = ('oracle_view', 'mean_view', 'global_local_prototype')
    if perturbation not in ('none',) + feature_modes + direction_modes:
        raise ValueError('Unsupported PERTURBATION')
    if perturbation != 'none':
        if method != 'fedavg' or split != 'view' or sam != 'none' or settings.get('EARLY_WEIGHT', 0) > 0 or settings.get('LOCAL_BLOCKS') or settings.get('CONFLICT_GROUP') or objective != ('prototype' if perturbation == 'prototype_global_local' else 'baseline'):
            raise ValueError('Unsupported feature perturbation combination')
        if any(key not in settings or not isinstance(settings[key], (int, float)) or not math.isfinite(settings[key]) for key in ('VIEW_ALPHA', 'VIEW_LAMBDA')):
            raise ValueError('Feature perturbation requires finite VIEW_ALPHA and VIEW_LAMBDA')
        if perturbation == 'cross_model_norm_matched' and (not isinstance(settings.get('NORM_EPS', 1e-12), (int, float)) or not math.isfinite(settings.get('NORM_EPS', 1e-12)) or settings.get('NORM_EPS', 1e-12) <= 0):
            raise ValueError('NORM_EPS must be positive and finite')
    elif any(key in settings for key in ('VIEW_ALPHA', 'VIEW_LAMBDA', 'NORM_EPS')):
        raise ValueError('Feature perturbation settings require PERTURBATION')
    blocks = settings.get('LOCAL_BLOCKS', [])
    if not isinstance(blocks, list) or any(not isinstance(i, int) or i < 1 for i in blocks) or len(set(blocks)) != len(blocks):
        raise ValueError('LOCAL_BLOCKS must be unique positive block numbers')
    if blocks and (method != 'fedavg' or split != 'view' or objective != 'baseline' or sam != 'none'):
        raise ValueError('LOCAL_BLOCKS requires baseline view FedAvg')
    group = settings.get('CONFLICT_GROUP')
    if group is not None:
        beta = settings.get('CONFLICT_BETA')
        if group not in ('early', 'all') or not isinstance(beta, (int, float)) or not math.isfinite(beta) or settings.get('INTERVENTION_COMPONENT', 'conflict') not in ('agree', 'conflict'):
            raise ValueError('Invalid conflict aggregation settings')
        if blocks or method != 'fedavg' or split != 'view' or objective != 'baseline' or sam != 'none':
            raise ValueError('Conflict aggregation requires baseline view FedAvg without local blocks')
    elif 'CONFLICT_BETA' in settings or 'INTERVENTION_COMPONENT' in settings:
        raise ValueError('Conflict settings require CONFLICT_GROUP')
    stop = settings.get('STOP_ROUND', settings['ROUNDS'])
    if not isinstance(stop, int) or not 1 <= stop <= settings['ROUNDS']:
        raise ValueError('STOP_ROUND must be within ROUNDS')
    return settings
