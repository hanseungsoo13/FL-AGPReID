"""Sequential two-client VDT simulation using FastReID components."""
import copy
import json
import random
import shutil
from pathlib import Path
import numpy as np
import torch
from fastreid.config import get_cfg
from fastreid.data.common import CommDataset
from fastreid.data.build import build_reid_train_loader, fast_batch_collator
from fastreid.data.transforms import build_transforms
from fastreid.modeling import build_model
from fastreid.solver import build_optimizer
from fastreid.utils.events import EventStorage
from fastreid.data.datasets.agreidv2 import split_train_ids
from .aggregation import weighted_average, fedavg_weights
from .data import load_data, split_clients
from .runner import local_step_count, learning_rate_factor, run_rounds, run_clients
from .partial_aggregation import compose_client_backbone, aggregate_shared_backbone
from .conflict_aggregation import conflict_aggregate
from .early_consistency import early_patch_tokens, patch_consistency_loss
from .mixed_partition import mixed_clients
from .report import fastreid_manifest
from .output_paths import reserve_run_directory
from .feature_perturbation import (make_teachers, make_cross_teachers, make_matched_teachers,
    feature_shift, matched_feature_shift, perturbed_triplet as feature_perturbed_triplet)
from .direction_perturbation import (oracle_directions_for_round, mean_directions,
    global_local_directions_for_round, oracle_perturb_triplet, prototype_perturbed_triplet)
from .fedsupwa import dps_mask, suppress_update, softmax_weights, batch_performance, update_statistics, mask_layer_means, dps_analysis
from .rng import preserve_rng
from .camera_objectives import moon_loss, prototype_loss, dual_prototype_loss, snapshot_view_teachers, relaxed_contrastive_loss
from .view_sam import trajectory_direction, perturb_parameters, restore_parameters, make_oracle_loader, oracle_loss
from torch.utils.data import DataLoader



def make_cfg(s, num_classes, pretrain):
    cfg = get_cfg()
    cfg.merge_from_file(s['VDT_CONFIG'])
    cfg.MODEL.DEVICE = s['DEVICE']
    cfg.MODEL.HEADS.NUM_CLASSES = num_classes
    cfg.MODEL.BACKBONE.PRETRAIN = pretrain
    cfg.MODEL.BACKBONE.PRETRAIN_PATH = s['PRETRAIN']
    cfg.MODEL.LOSSES.CE.VIEW_ID = False
    cfg.MODEL.LOSSES.CE.VIEW_OREG = False
    cfg.SOLVER.IMS_PER_BATCH = s['BATCH_SIZE']
    cfg.SOLVER.BASE_LR = s['LR']
    cfg.DATALOADER.NUM_INSTANCE = s['INSTANCES']
    cfg.DATALOADER.NUM_WORKERS = s['WORKERS']
    return cfg


def train(settings, save_start_round0=False, client_partition=None, perturbation=None):
    s = dict(settings)
    if not isinstance(s.get('CHECKPOINT_PERIOD', 1), int) or s.get('CHECKPOINT_PERIOD', 1) < 1:
        raise ValueError('CHECKPOINT_PERIOD must be a positive integer')
    if not isinstance(s.get('ROUND_CHECKPOINT_PERIOD', 1), int) or s.get('ROUND_CHECKPOINT_PERIOD', 1) < 1:
        raise ValueError('ROUND_CHECKPOINT_PERIOD must be a positive integer')
    blocks = s.get('LOCAL_BLOCKS', [])
    if blocks and (s['METHOD'] != 'fedavg' or s.get('CLIENT_SPLIT', 'view') != 'view' or s.get('CAMERA_OBJECTIVE', 'baseline') != 'baseline' or s.get('VIEW_SAM', 'none') != 'none'):
        raise ValueError('LOCAL_BLOCKS requires baseline view FedAvg')
    conflict_group = s.get('CONFLICT_GROUP')
    if conflict_group and (blocks or s['METHOD'] != 'fedavg' or s.get('CLIENT_SPLIT', 'view') != 'view' or s.get('CAMERA_OBJECTIVE', 'baseline') != 'baseline' or s.get('VIEW_SAM', 'none') != 'none'):
        raise ValueError('CONFLICT_GROUP requires baseline view FedAvg without local blocks')
    perturbation = perturbation or s.get('PERTURBATION', 'none')
    feature_modes = ('global_local_feature', 'cross_model_feature', 'cross_model_norm_matched', 'prototype_global_local')
    direction_modes = ('oracle_view', 'mean_view', 'global_local_prototype')
    if perturbation not in ('none',) + feature_modes + direction_modes:
        raise ValueError('Unsupported PERTURBATION')
    if perturbation != 'none' and (s['METHOD'] != 'fedavg' or s.get('CLIENT_SPLIT') != 'view' or s.get('VIEW_SAM', 'none') != 'none' or blocks or conflict_group or s.get('EARLY_WEIGHT', 0) > 0 or s.get('CAMERA_OBJECTIVE', 'baseline') != ('prototype' if perturbation == 'prototype_global_local' else 'baseline')):
        raise ValueError('Unsupported feature perturbation combination')
    early_enabled = s.get('EARLY_WEIGHT', 0) > 0
    if early_enabled and (s['DATASET'] != 'cargo' or s['METHOD'] != 'fedavg' or s.get('CLIENT_SPLIT') != 'view' or s.get('CAMERA_OBJECTIVE', 'baseline') not in ('baseline', 'prototype') or s.get('VIEW_SAM', 'none') != 'none' or s.get('EARLY_BLOCK') != 6 or blocks or conflict_group):
        raise ValueError('Early consistency requires CARGO view FedAvg at block 6')
    random.seed(s['SEED']); np.random.seed(s['SEED']); torch.manual_seed(s['SEED'])
    if not Path(s['PRETRAIN']).is_file():
        raise FileNotFoundError('Pretrained VDT weights missing: {}'.format(s['PRETRAIN']))
    data, _, _ = load_data(s)
    data, val = split_train_ids(data, s['VAL_FRACTION'], s['SEED'], s.get('TOY_IDS'))
    if s.get('CLIENT_SPLIT', 'view') == 'camera':
        if s['DATASET'] not in ('cargo', 'agreidv2', 'cp2108') or s['METHOD'] not in ('fedavg', 'local'):
            raise ValueError('Camera clients currently support CARGO, AG-ReID v2 and CP2108 FedAvg and local training')
        clients = split_clients(data, s['DATASET'], 'camera')
        if s.get('CAMERAS'):
            missing = set(s['CAMERAS']) - set(clients)
            if missing:
                raise ValueError('Cameras with no training samples: {}'.format(sorted(missing)))
            clients = {name: clients[name] for name in clients if name in s['CAMERAS']}
        print('Camera clients: {}'.format({k: len(v) for k, v in clients.items()}), flush=True)
    elif s.get('CLIENT_SPLIT', 'view') == 'view':
        partition = client_partition or s.get('CLIENT_PARTITION', 'view')
        if partition == 'mixed_view':
            clients, audit = mixed_clients(data, s['SEED'])
            print('MIXED_AUDIT='+json.dumps(audit, sort_keys=True), flush=True)
            Path(s['AUDIT_PATH']).write_text(json.dumps(audit, indent=2))
        elif partition == 'view':
            clients = split_clients(data, s['DATASET'], 'view')
        else:
            raise ValueError('Unsupported CLIENT_PARTITION')
    else:
        raise ValueError('CLIENT_SPLIT must be view or camera')
    sam_method = s.get('VIEW_SAM', 'none')
    if sam_method not in ('none', 'fedsam', 'fedlesam', 'oracle'):
        raise ValueError('Invalid VIEW_SAM')
    if sam_method != 'none' and (s['METHOD'] != 'fedavg' or s.get('CLIENT_SPLIT') != 'view' or s.get('CAMERA_OBJECTIVE', 'baseline') != 'baseline'):
        raise ValueError('VIEW_SAM requires baseline objective with view-client FedAvg')
    if sam_method != 'none' and float(s.get('SAM_RHO', 0.0)) < 0:
        raise ValueError('SAM_RHO must be nonnegative')
    batch, instances = s['BATCH_SIZE'], s['INSTANCES']
    if batch % instances or batch < 2 * instances:
        raise ValueError('BATCH_SIZE must be a multiple of INSTANCES and contain at least two IDs')
    for name, items in clients.items():
        if len({x[1] for x in items}) < batch // instances or len(items) < batch:
            raise ValueError('{} has too few IDs or images for the configured batch'.format(name))
    output = reserve_run_directory(s['OUTPUT'])
    s['OUTPUT'] = str(output)
    print('Output directory: {}'.format(output), flush=True)
    states, sizes, loaders, cfgs = {}, {}, {}, {}
    initial = None
    for name, items in clients.items():
        cfg = make_cfg(s, len({x[1] for x in items}), initial is None)
        ds = CommDataset(items, build_transforms(cfg, is_train=True), relabel=True, image_format='RGB' if s['DATASET'] == 'cp2108' else None)
        model = build_model(cfg)
        if initial is None:
            initial = {k: v.detach().cpu().clone() for k, v in model.backbone.state_dict().items()}
        else:
            model.backbone.load_state_dict(initial)
        states[name] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        cfgs[name] = cfg
        loaders[name] = build_reid_train_loader(cfg, train_set=ds)
        sizes[name] = len(items)
        del model
    print('TRAINING_MANIFEST ' + json.dumps(fastreid_manifest(s, cfgs[next(iter(cfgs))], perturbation, client_partition), sort_keys=True), flush=True)
    objective = s.get('CAMERA_OBJECTIVE', 'baseline')
    if objective not in ('baseline', 'moon', 'prototype', 'dual_prototype', 'fedrcl') or (objective != 'baseline' and (s['METHOD'] != 'fedavg' or (s.get('CLIENT_SPLIT') != 'camera' and s.get('CLIENT_SPLIT') != 'view'))):
        raise ValueError('Camera objective requires camera FedAvg')
    if objective == 'dual_prototype' and s.get('CLIENT_SPLIT') != 'view':
        raise ValueError('Dual prototype requires view clients')
    is_supwa = s['METHOD'] == 'fedsupwa'
    if s['METHOD'] not in ('local', 'fedavg', 'fedsupwa'):
        raise ValueError('METHOD must be local, fedavg or fedsupwa')
    aggregation_weighting = s.get('AGGREGATION_WEIGHTING', 'samples')
    if aggregation_weighting != 'samples' and s['METHOD'] != 'fedavg':
        raise ValueError('AGGREGATION_WEIGHTING is supported for FedAvg only')
    fedavg_weights([1, 1], aggregation_weighting)
    dps_enabled = is_supwa and s.get('DPS_ENABLED', True)
    dwa_enabled = is_supwa and s.get('DWA_ENABLED', True)
    analyze_dps = s.get('ANALYZE_DPS', False)
    if analyze_dps and not dps_enabled:
        raise ValueError('ANALYZE_DPS requires METHOD: fedsupwa and DPS_ENABLED: true')
    masks = {name: {} for name in clients}
    parameter_keys = None
    global_backbone = initial
    start_round = 0
    previous_global = None
    if s.get('RESUME_CHECKPOINT'):
        checkpoint = torch.load(s['RESUME_CHECKPOINT'], map_location='cpu')
        start_round = checkpoint['round']
        states = checkpoint['clients']
        global_backbone = checkpoint['global_backbone']
        previous_global = checkpoint.get('sam_previous_global')
        if sam_method == 'fedlesam' and start_round > 0 and previous_global is None:
            raise ValueError('FedLESAM resume requires sam_previous_global in the checkpoint')
        print('Resuming from round {}'.format(start_round), flush=True)
    if save_start_round0 and start_round == 0:
        torch.save({'round': 0, 'global_backbone': global_backbone, 'clients': states}, str(output / 'start_round0.pth'))
    iterations = {name: iter(loader) for name, loader in loaders.items()}
    oracle_iter = None
    if sam_method == 'oracle':
        oracle_iter = iter(make_oracle_loader(cfgs['Aerial'], data, int(s.get('ORACLE_IDENTITIES', 8)), int(s.get('ORACLE_IMAGES_PER_VIEW', 2)), s['DATASET']))
    def train_round(round_no):
        nonlocal global_backbone, previous_global, masks, parameter_keys
        round_start_global = global_backbone
        round_previous_states = dict(states) if perturbation in ('cross_model_feature', 'cross_model_norm_matched') else None
        directions = None
        if perturbation == 'oracle_view':
            print('Generating prototypes round={}'.format(round_no + 1), flush=True)
            directions = oracle_directions_for_round(s, data, clients, cfgs['Aerial'], global_backbone)
        elif perturbation == 'mean_view':
            print('Generating prototypes round={}'.format(round_no + 1), flush=True)
            directions = mean_directions(s, data, clients, cfgs['Aerial'], global_backbone)
        elif perturbation == 'global_local_prototype' and round_no > 0:
            directions = global_local_directions_for_round(s, clients, cfgs, states, global_backbone, round_no + 1)
        round_teachers = snapshot_view_teachers(states, global_backbone, round_no) if objective == 'dual_prototype' else None
        sam_trajectory = trajectory_direction(previous_global, global_backbone) if sam_method == 'fedlesam' and previous_global is not None else None
        backs = []
        raw_backs, scores, client_metrics = [], [], {}
        def train_client(name):
            nonlocal parameter_keys
            cfg = cfgs[name]
            cfg.MODEL.BACKBONE.PRETRAIN = False
            model = build_model(cfg)
            model.load_state_dict(states[name])
            if s['METHOD'] in ('fedavg', 'fedsupwa'): model.backbone.load_state_dict(global_backbone)
            feature_teachers = None
            if perturbation in feature_modes and round_no > 0:
                if perturbation == 'cross_model_feature':
                    feature_teachers = make_cross_teachers(model, round_previous_states, name)
                elif perturbation == 'cross_model_norm_matched':
                    feature_teachers = make_matched_teachers(model, round_previous_states, name)
                else:
                    feature_teachers = make_teachers(model, states[name])
            if blocks:
                local = {k[len('backbone.'):]: v for k, v in states[name].items() if k.startswith('backbone.')}
                model.backbone.load_state_dict(compose_client_backbone(global_backbone, local, {i - 1 for i in blocks}))
            if is_supwa and parameter_keys is None:
                parameter_keys = {key for key, p in model.backbone.named_parameters() if p.is_floating_point()}
            teacher = previous = prototypes = None
            if objective == 'moon' and round_no > 0:
                teacher = copy.deepcopy(model.backbone).eval()
                previous = copy.deepcopy(model.backbone).eval()
                previous.load_state_dict({k[len('backbone.'):]: v for k, v in states[name].items() if k.startswith('backbone.')})
                for frozen in (teacher, previous):
                    for parameter in frozen.parameters(): parameter.requires_grad_(False)
            if objective == 'prototype':
                model.eval()
                prototype_ds = CommDataset(clients[name], build_transforms(cfg, is_train=False), relabel=True, image_format='RGB' if s['DATASET'] == 'cp2108' else None)
                prototype_loader = DataLoader(prototype_ds, batch_size=batch, num_workers=s['WORKERS'], collate_fn=fast_batch_collator)
                sums = torch.zeros((prototype_ds.num_classes, cfg.MODEL.BACKBONE.FEAT_DIM), device=s['DEVICE'])
                counts = torch.zeros(prototype_ds.num_classes, device=s['DEVICE'])
                with torch.no_grad():
                    for proto_batch in prototype_loader:
                        images = proto_batch['images'].to(s['DEVICE'])
                        images = (images - model.pixel_mean) / model.pixel_std
                        labels = proto_batch['targets'].to(s['DEVICE'])
                        features = model.backbone(images).flatten(1).float()
                        sums.index_add_(0, labels, features)
                        counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float))
                if (counts == 0).any(): raise ValueError('Missing local prototype')
                prototypes = sums / counts[:, None]
                print('round={} client={} local_prototypes={}'.format(round_no + 1, name, len(prototypes)), flush=True)
            if objective == 'dual_prototype':
                model.eval()
                prototype_ds = CommDataset(clients[name], build_transforms(cfg, is_train=False), relabel=True, image_format='RGB' if s['DATASET'] == 'cp2108' else None)
                prototype_loader = DataLoader(prototype_ds, batch_size=batch, num_workers=s['WORKERS'], collate_fn=fast_batch_collator)
                opposite = 'Ground' if name == 'Aerial' else 'Aerial'
                prototypes = []
                for teacher_name in (name, opposite):
                    model.backbone.load_state_dict(round_teachers[teacher_name])
                    sums = torch.zeros((prototype_ds.num_classes, cfg.MODEL.BACKBONE.FEAT_DIM), device=s['DEVICE'])
                    counts = torch.zeros(prototype_ds.num_classes, device=s['DEVICE'])
                    with torch.no_grad():
                        for proto_batch in prototype_loader:
                            images = proto_batch['images'].to(s['DEVICE'])
                            images = (images - model.pixel_mean) / model.pixel_std
                            labels = proto_batch['targets'].to(s['DEVICE'])
                            features = model.backbone(images).flatten(1).float()
                            sums.index_add_(0, labels, features)
                            counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float))
                    if (counts == 0).any(): raise ValueError('Missing local prototype')
                    prototypes.append(sums / counts[:, None])
                model.backbone.load_state_dict(global_backbone)
                print('round={} client={} dual_prototypes={} same_teacher={} opposite_teacher={}'.format(round_no + 1, name, prototype_ds.num_classes, name, opposite), flush=True)
            if early_enabled:
                early_teacher = copy.deepcopy(model.backbone).eval()
                for parameter in early_teacher.parameters(): parameter.requires_grad_(False)
            model.train()
            client_trajectory = ({'backbone.' + k: v.to(model.device) for k, v in sam_trajectory.items()}
                                 if sam_trajectory is not None else None)
            captured = {}
            handles = []
            if feature_teachers is not None or directions is not None:
                handles.append(model.backbone.register_forward_hook(lambda module, inputs, output: captured.__setitem__('gl_feature', output)))
            if early_enabled:
                handles.append(model.backbone.blocks[s['EARLY_BLOCK'] - 1].register_forward_hook(lambda module, inputs, output: captured.__setitem__('early_patches', output[:, 1:, :])))
            if objective in ('moon', 'prototype', 'dual_prototype'):
                handles.append(model.backbone.register_forward_hook(lambda module, inputs, output: captured.__setitem__('final', output.flatten(1))))
            if objective == 'fedrcl':
                for index in s['RCL_BLOCKS']:
                    handles.append(model.backbone.blocks[index - 1].register_forward_hook(lambda module, inputs, output, index=index: captured.__setitem__(index, output[:, 0])))
            optimizer, _ = build_optimizer(cfg, model, contiguous=False)
            scaler = torch.cuda.amp.GradScaler(enabled=s['AMP'] and s['DEVICE'].startswith('cuda'))
            steps = len(clients[name]) // batch
            local_updates = local_step_count(len(clients[name]), batch, s['LOCAL_EPOCHS'])
            total = s['ROUNDS'] * local_updates
            iteration = iterations[name]
            with EventStorage() as storage:
                for j in range(local_updates):
                    step = round_no * s['LOCAL_EPOCHS'] * steps + j
                    lr_factor = learning_rate_factor(step, total, s['WARMUP_FRACTION'])
                    for group in optimizer.param_groups: group['lr'] = s['LR'] * lr_factor
                    batch_data = next(iteration)
                    if dwa_enabled and j == s['LOCAL_EPOCHS'] * steps - 1:
                        score_batch = {key: batch_data[key].clone() for key in ('images', 'targets', 'camids')}
                    for key in ('images', 'targets', 'camids'):
                        batch_data[key] = batch_data[key].to(s['DEVICE'])
                    feature_direction = None
                    if feature_teachers is not None:
                        if perturbation == 'cross_model_norm_matched':
                            feature_direction = matched_feature_shift(model, feature_teachers, batch_data['images'], eps=float(s.get('NORM_EPS', 1e-12)))
                        else:
                            feature_direction = feature_shift(model, feature_teachers, batch_data['images'])
                    optimizer.zero_grad()
                    if early_enabled:
                        with torch.no_grad():
                            teacher_images = (batch_data['images'] - model.pixel_mean) / model.pixel_std
                            teacher_patches = early_patch_tokens(early_teacher, teacher_images, s['EARLY_BLOCK'])
                    sam_params = {k: p for k, p in model.named_parameters() if p.requires_grad}
                    saved_sam = {}
                    if sam_method != 'none':
                        direction = None
                        if sam_method in ('fedsam', 'oracle'):
                            # Restore buffers after the direction pass, so BN updates only on the actual local loss.
                            buffers = {k: v.detach().clone() for k, v in model.named_buffers()}
                            if sam_method == 'fedsam':
                                first_batch = dict(batch_data)
                                first_batch['images'] = batch_data['images'].clone()
                                first_loss = sum(model(first_batch).values())
                                target_params = sam_params
                            else:
                                first_loss = oracle_loss(model, next(oracle_iter))
                                target_params = {k: v for k, v in sam_params.items() if k.startswith('backbone.')}
                            gradients = torch.autograd.grad(first_loss, list(target_params.values()), allow_unused=True)
                            direction = {k: g.detach() for (k, _), g in zip(target_params.items(), gradients) if g is not None}
                            with torch.no_grad():
                                for k, value in model.named_buffers(): value.copy_(buffers[k])
                            del first_loss, gradients, buffers
                        elif client_trajectory is not None:
                            direction = client_trajectory
                        if direction is not None:
                            saved_sam = perturb_parameters(sam_params, direction, float(s.get('SAM_RHO', 0.05)))
                    with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                        loss = sum(model(batch_data).values())
                        extra = None
                        if objective == 'moon' and teacher is not None:
                            with torch.no_grad():
                                positive = teacher(batch_data['images']).flatten(1)
                                negative = previous(batch_data['images']).flatten(1)
                            extra = moon_loss(captured['final'], positive, negative, s['OBJECTIVE_TEMPERATURE'])
                        elif objective == 'prototype':
                            extra = prototype_loss(captured['final'], batch_data['targets'], prototypes, s['OBJECTIVE_TEMPERATURE'])
                        elif objective == 'dual_prototype':
                            extra = dual_prototype_loss(captured['final'], batch_data['targets'], prototypes[0], prototypes[1], s['OBJECTIVE_TEMPERATURE'])
                        elif objective == 'fedrcl':
                            extra = torch.stack([relaxed_contrastive_loss(captured[index], batch_data['targets'], s['OBJECTIVE_TEMPERATURE'], s['RCL_THRESHOLD'], s['RCL_BETA']) for index in s['RCL_BLOCKS']]).mean()
                        if extra is not None: loss = loss + s['OBJECTIVE_WEIGHT'] * extra
                        if feature_direction is not None:
                            feature_extra = feature_perturbed_triplet(captured['gl_feature'], batch_data['targets'], feature_direction, s['VIEW_ALPHA'], batch_data['img_paths'])
                            loss = loss + s['VIEW_LAMBDA'] * feature_extra
                            if objective == 'baseline': extra = feature_extra
                        if directions is not None:
                            if perturbation == 'global_local_prototype':
                                extra = prototype_perturbed_triplet(captured['gl_feature'], batch_data['targets'], directions[name], s['VIEW_ALPHA'], batch_data['img_paths'])
                            else:
                                extra = oracle_perturb_triplet(captured['gl_feature'], batch_data['targets'], directions[name][0], directions[name][1], name, s['VIEW_ALPHA'])
                            loss = loss + s['VIEW_LAMBDA'] * extra
                        if early_enabled:
                            early_loss = patch_consistency_loss(captured['early_patches'], teacher_patches)
                            loss = loss + s['EARLY_WEIGHT'] * early_loss
                    if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
                    scaler.scale(loss).backward()
                    restore_parameters(sam_params, saved_sam)
                    scaler.step(optimizer); scaler.update()
                    storage.step()
            for handle in handles: handle.remove()
            local_backbone = {k: v.detach().cpu().clone() for k, v in model.backbone.state_dict().items()}
            if is_supwa:
                raw_backs.append(local_backbone)
                if dps_enabled:
                    local_backbone = suppress_update(global_backbone, local_backbone, masks[name])
                client_metrics[name] = {'mask_mean_by_layer': mask_layer_means(masks[name]) if masks[name] else {('.'.join(k.split('.')[:2]) if k.startswith('blocks.') else k.split('.')[0]): 1.0 for k in sorted(parameter_keys)}}
                if dwa_enabled:
                    model.eval()
                    model.backbone.load_state_dict(global_backbone)
                    before = batch_performance(model, score_batch)
                    model.backbone.load_state_dict(local_backbone)
                    after = batch_performance(model, score_batch)
                    score = after['mAP'] - before['mAP'] + after['accuracy'] - before['accuracy']
                    scores.append(score)
                    client_metrics[name].update({'before': before, 'after': after, 'score': score})
                else:
                    model.backbone.load_state_dict(local_backbone)
            states[name] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            backs.append(local_backbone)
            print('round={} client={} loss={:.4f} objective={} updates={}'.format(round_no + 1, name, loss.item(), 'none' if extra is None else '{:.4f}'.format(extra.item()), steps * s['LOCAL_EPOCHS']), flush=True)
            if early_enabled:
                print('round={} client={} early_consistency={:.6f}'.format(round_no + 1, name, early_loss.item()), flush=True)
                del early_teacher, teacher_images, teacher_patches
            del model, optimizer, teacher, previous, prototypes
        run_clients(clients, train_client)
        if s['METHOD'] in ('fedavg', 'fedsupwa'):
            if is_supwa:
                weights = softmax_weights(scores) if dwa_enabled else [sizes[n] / sum(sizes.values()) for n in clients]
                raw_stats = update_statistics(global_backbone, raw_backs, parameter_keys)
                suppressed_stats = update_statistics(global_backbone, backs, parameter_keys)
                dps_metrics = dps_analysis(global_backbone, raw_backs, [masks[name] for name in clients], parameter_keys, first_round=(round_no == 0), suppressed_states=backs) if analyze_dps else None
                new_global = weighted_average(backs, weights)
                if dps_enabled:
                    masks = {name: dps_mask(new_global, state, parameter_keys, float(s.get('DPS_EPSILON', 1e-4))) for name, state in zip(clients, backs)}
                for i, name in enumerate(clients):
                    client_metrics[name].update({'weight': weights[i], 'raw_update_norm': raw_stats['norms'][i], 'suppressed_update_norm': suppressed_stats['norms'][i]})
                global_backbone = new_global
                cross_view = validation_cross_view(s, cfgs, states, global_backbone, val) if val and s.get('CROSS_VIEW_EVAL_PERIOD', 0) and (round_no + 1) % s['CROSS_VIEW_EVAL_PERIOD'] == 0 else {'available': False, 'reason': 'no validation IDs' if not val else 'not scheduled'}
                record = {'round': round_no + 1, 'clients': client_metrics, 'raw_update_cosine': raw_stats['cosine'], 'suppressed_update_cosine': suppressed_stats['cosine'], 'cross_view': cross_view}
                if analyze_dps:
                    record['dps_analysis'] = dps_metrics
                with (output / 'round_metrics.jsonl').open('a') as f: f.write(json.dumps(record, allow_nan=False) + '\n')
                print('FedSupWA round={} weights={} scores={}'.format(round_no + 1, weights, scores), flush=True)
            else:
                if blocks:
                    global_backbone = aggregate_shared_backbone(round_start_global, backs, fedavg_weights([sizes[n] for n in clients], aggregation_weighting), {i - 1 for i in blocks})
                elif conflict_group:
                    global_backbone, conflict_info = conflict_aggregate(round_start_global, backs, fedavg_weights([sizes[n] for n in clients], aggregation_weighting), conflict_group, s['CONFLICT_BETA'], s.get('INTERVENTION_COMPONENT', 'conflict'))
                    print('ComponentFedAvg round={} group={} component={} beta={} max_norm_error={:.3g}'.format(round_no + 1, conflict_info['group'], conflict_info['component'], conflict_info['beta'], conflict_info['max_relative_norm_error']), flush=True)
                else:
                    global_backbone = weighted_average(backs, fedavg_weights([sizes[n] for n in clients], aggregation_weighting))
        if sam_method == 'fedlesam': previous_global = round_start_global
        save_period = s.get('CHECKPOINT_PERIOD', 1)
        if (round_no + 1) % save_period == 0 or round_no + 1 == s['ROUNDS']:
            torch.save({'settings': s, 'round': round_no + 1, 'global_backbone': global_backbone if s['METHOD'] in ('fedavg', 'fedsupwa') else None, 'clients': states, 'global_clients': None, 'sizes': sizes, 'train_ids': sorted({x[1] for x in data}), 'val_ids': sorted({x[1] for x in val}), 'sam_previous_global': previous_global if sam_method == 'fedlesam' else None}, str(output / 'checkpoint.pth'))
            period = s.get('ROUND_CHECKPOINT_PERIOD', 1)
            if s.get('SAVE_ROUND_CHECKPOINTS', False) and (round_no + 1) % period == 0:
                shutil.copyfile(str(output / 'checkpoint.pth'), str(output / ('round_%02d.pth' % (round_no + 1))))

    run_rounds(start_round, min(s['ROUNDS'], s.get('STOP_ROUND', s['ROUNDS'])), train_round)


def validation_cross_view(s, cfgs, states, backbone, val):
    """Do not let validation change the training RNG stream."""
    with preserve_rng():
        return _validation_cross_view(s, cfgs, states, backbone, val)


def _validation_cross_view(s, cfgs, states, backbone, val):
    """Evaluate only held-out training IDs using eval_fl's validation protocol."""
    from tools.eval_fl import extract
    from .evaluation import retrieval_metrics
    grouped = {}
    for item in val: grouped.setdefault((item[1], item[2]), []).append(item)
    query, gallery = [], []
    for items in grouped.values():
        query.extend(items[::2]); gallery.extend(items[1::2])
    cfg = cfgs['Aerial']
    model = build_model(cfg)
    model.load_state_dict(states['Aerial']); model.backbone.load_state_dict(backbone); model.eval()
    subsets, vectors = {}, {}
    for view in ('Aerial', 'Ground'):
        for kind, items in (('q', query), ('g', gallery)):
            selected = [x for x in items if x[3] == view]
            subsets[view, kind] = selected
            vectors[view, kind] = extract(model, cfg, selected, s['BATCH_SIZE'])
    result = {'available': True, 'split': 'held-out train IDs'}
    for a, b, label in (('Aerial', 'Ground', 'AG'), ('Ground', 'Aerial', 'GA')):
        rows = []
        for i, vector in enumerate(vectors[a, 'q']):
            dist = (1 - torch.mv(vectors[b, 'g'], vector)).numpy()[None, :]
            rows.append(retrieval_metrics(dist, subsets[a, 'q'][i:i+1], subsets[b, 'g']))
        valid = sum(r['valid_queries'] for r in rows)
        result[label] = {'valid_queries': valid, 'mAP': sum(r['mAP'] for r in rows if r['valid_queries']) / valid if valid else None}
    return result
