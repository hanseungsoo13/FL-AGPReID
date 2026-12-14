"""Sequential two-client VDT simulation using FastReID components."""
import copy
import json
import math
import random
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
from .data import load_data
from .fedsupwa import dps_mask, suppress_update, softmax_weights, batch_performance, update_statistics, mask_layer_means, dps_analysis
from .ditto import backbone_penalty, reference_parameters, round_steps, preserve_rng, log_penalty, PersonalIdentitySampler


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


def train(settings):
    s = settings
    random.seed(s['SEED']); np.random.seed(s['SEED']); torch.manual_seed(s['SEED'])
    if Path(s['OUTPUT']).exists():
        raise FileExistsError('Choose a new OUTPUT directory: {}'.format(s['OUTPUT']))
    if not Path(s['PRETRAIN']).is_file():
        raise FileNotFoundError('Pretrained VDT weights missing: {}'.format(s['PRETRAIN']))
    data, _, _ = load_data(s)
    data, val = split_train_ids(data, s['VAL_FRACTION'], s['SEED'], s.get('TOY_IDS'))
    clients = {v: [x for x in data if x[3] == v] for v in ('Aerial', 'Ground')}
    batch, instances = s['BATCH_SIZE'], s['INSTANCES']
    if batch % instances or batch < 2 * instances:
        raise ValueError('BATCH_SIZE must be a multiple of INSTANCES and contain at least two IDs')
    for name, items in clients.items():
        if len({x[1] for x in items}) < batch // instances or len(items) < batch:
            raise ValueError('{} has too few IDs or images for the configured batch'.format(name))
    output = Path(s['OUTPUT']); output.mkdir(parents=True)
    states, sizes, loaders, cfgs = {}, {}, {}, {}
    initial = None
    for name, items in clients.items():
        cfg = make_cfg(s, len({x[1] for x in items}), initial is None)
        ds = CommDataset(items, build_transforms(cfg, is_train=True), relabel=True)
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
    is_ditto = s['METHOD'] == 'ditto'
    is_supwa = s['METHOD'] == 'fedsupwa'
    if s['METHOD'] not in ('local', 'fedavg', 'ditto', 'fedsupwa'):
        raise ValueError('METHOD must be local, fedavg, ditto or fedsupwa')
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
    personal_models, personal_optimizers, personal_scalers, personal_loaders = {}, {}, {}, {}
    if is_ditto:
        lam = float(s['DITTO_LAMBDA'])
        if lam < 0 or s['PERSONAL_EPOCHS'] <= 0:
            raise ValueError('DITTO_LAMBDA must be nonnegative and PERSONAL_EPOCHS positive')
        # Isolate personal initialization; asynchronous global loading can still affect reproducibility.
        with preserve_rng():
            for name in clients:
                cfg = cfgs[name].clone()
                cfg.MODEL.BACKBONE.PRETRAIN = False
                cfg.SOLVER.BASE_LR = s['PERSONAL_LR']
                model = build_model(cfg); model.load_state_dict(states[name]); model.train()
                optimizer, _ = build_optimizer(cfg, model, contiguous=False)
                personal_models[name] = model
                personal_optimizers[name] = optimizer
                personal_scalers[name] = torch.cuda.amp.GradScaler(enabled=s['AMP'] and s['DEVICE'].startswith('cuda'))
                ds = loaders[name].dataset
                seed = s['SEED'] + 20000 + (name == 'Ground')
                sampler = PersonalIdentitySampler(ds.img_items, batch, instances, seed)
                generator = torch.Generator().manual_seed(seed)
                personal_loaders[name] = iter(torch.utils.data.DataLoader(ds, batch_size=batch, sampler=sampler, num_workers=s['WORKERS'], collate_fn=fast_batch_collator, pin_memory=True, generator=generator))
    global_backbone = initial
    for round_no in range(s['ROUNDS']):
        backs = []
        raw_backs, scores, client_metrics = [], [], {}
        for name in clients:
            cfg = cfgs[name]
            cfg.MODEL.BACKBONE.PRETRAIN = False
            model = build_model(cfg)
            model.load_state_dict(states[name])
            if s['METHOD'] in ('fedavg', 'ditto', 'fedsupwa'): model.backbone.load_state_dict(global_backbone)
            if is_supwa and parameter_keys is None:
                parameter_keys = {key for key, p in model.backbone.named_parameters() if p.is_floating_point()}
            model.train()
            optimizer, _ = build_optimizer(cfg, model, contiguous=False)
            scaler = torch.cuda.amp.GradScaler(enabled=s['AMP'] and s['DEVICE'].startswith('cuda'))
            steps = len(clients[name]) // batch
            total = s['ROUNDS'] * s['LOCAL_EPOCHS'] * steps
            warmup = max(1, int(total * s['WARMUP_FRACTION']))
            iteration = iter(loaders[name])
            with EventStorage() as storage:
                for j in range(s['LOCAL_EPOCHS'] * steps):
                    step = round_no * s['LOCAL_EPOCHS'] * steps + j
                    lr_factor = (0.01 + 0.99 * step / warmup) if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
                    for group in optimizer.param_groups: group['lr'] = s['LR'] * lr_factor
                    batch_data = next(iteration)
                    if dwa_enabled and j == s['LOCAL_EPOCHS'] * steps - 1:
                        score_batch = {key: batch_data[key].clone() for key in ('images', 'targets', 'camids')}
                    for key in ('images', 'targets', 'camids'):
                        batch_data[key] = batch_data[key].to(s['DEVICE'])
                    optimizer.zero_grad()
                    with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                        loss = sum(model(batch_data).values())
                    if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
                    scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
                    storage.step()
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
            print('round={} client={} loss={:.4f} updates={}'.format(round_no + 1, name, loss.item(), steps * s['LOCAL_EPOCHS']), flush=True)
            del model, optimizer
            if is_ditto:
                # The reference is w^t, held fixed until both clients finish the round.
                with preserve_rng():
                    random.seed(s['SEED'] + 10000 + 2 * round_no + (name == 'Ground'))
                    np.random.seed(s['SEED'] + 10000 + 2 * round_no + (name == 'Ground'))
                    torch.manual_seed(s['SEED'] + 10000 + 2 * round_no + (name == 'Ground'))
                    personal = personal_models[name]
                    if s.get('PERSONAL_RESET_OPTIMIZER', False):
                        personal_cfg = cfgs[name].clone()
                        personal_cfg.SOLVER.BASE_LR = s['PERSONAL_LR']
                        personal_optimizers[name], _ = build_optimizer(personal_cfg, personal, contiguous=False)
                        personal_scalers[name] = torch.cuda.amp.GradScaler(enabled=s['AMP'] and s['DEVICE'].startswith('cuda'))
                    optim = personal_optimizers[name]
                    pscaler = personal_scalers[name]
                    reference = {key: global_backbone[key].to(s['DEVICE']) for key, _ in personal.backbone.named_parameters()}
                    nsteps = round_steps(steps, s['PERSONAL_EPOCHS'], round_no, s['ROUNDS'])
                    total_p = steps * s['PERSONAL_EPOCHS']
                    start_p = total_p * round_no // s['ROUNDS']
                    warmup_p = max(1, int(total_p * s['WARMUP_FRACTION']))
                    with EventStorage() as pstorage:
                        for j in range(nsteps):
                            step = start_p + j
                            factor = (0.01 + 0.99 * step / warmup_p) if step < warmup_p else 0.5 * (1 + math.cos(math.pi * (step - warmup_p) / max(1, total_p - warmup_p)))
                            for group in optim.param_groups: group['lr'] = s['PERSONAL_LR'] * factor
                            batch_data = next(personal_loaders[name])
                            for key in ('images', 'targets', 'camids'): batch_data[key] = batch_data[key].to(s['DEVICE'])
                            optim.zero_grad()
                            with torch.cuda.amp.autocast(enabled=pscaler.is_enabled()): reid_loss = sum(personal(batch_data).values())
                            penalty = backbone_penalty(personal.backbone, reference) if lam else None
                            loss = reid_loss + lam * penalty if lam else reid_loss
                            if lam and j == nsteps - 1: log_penalty(personal, reid_loss, penalty, lam, 'personal round={} client={}'.format(round_no + 1, name))
                            if not torch.isfinite(loss): raise RuntimeError('Non-finite personal loss')
                            pscaler.scale(loss).backward(); pscaler.step(optim); pscaler.update(); pstorage.step()
                    print('personal round={} client={} updates={} total_updates={}'.format(round_no + 1, name, nsteps, start_p + nsteps), flush=True)
                    del reference
        if s['METHOD'] in ('fedavg', 'ditto', 'fedsupwa'):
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
                global_backbone = weighted_average(backs, fedavg_weights([sizes[n] for n in clients], aggregation_weighting))
        checkpoint_clients = {name: {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} for name, model in personal_models.items()} if is_ditto else states
        torch.save({'settings': s, 'round': round_no + 1, 'global_backbone': global_backbone if s['METHOD'] in ('fedavg', 'ditto', 'fedsupwa') else None, 'clients': checkpoint_clients, 'global_clients': states if is_ditto else None, 'sizes': sizes, 'train_ids': sorted({x[1] for x in data}), 'val_ids': sorted({x[1] for x in val})}, str(output / 'checkpoint.pth'))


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
