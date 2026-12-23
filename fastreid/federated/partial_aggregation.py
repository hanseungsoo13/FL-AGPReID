"""Client-specific early blocks with sample-weighted shared FedAvg."""
from .aggregation import weighted_average


def is_local_block(key, blocks):
    p=key.split('.')
    return len(p)>2 and p[0]=='blocks' and p[1].isdigit() and int(p[1]) in blocks


def compose_client_backbone(global_backbone, local_backbone, blocks):
    if set(global_backbone)!=set(local_backbone):raise ValueError('Local/global backbone keys differ')
    return {k:(local_backbone[k] if is_local_block(k,blocks) else v) for k,v in global_backbone.items()}


def aggregate_shared_backbone(previous_global, local_backbones, weights, blocks):
    keys=set(previous_global)
    if any(set(x)!=keys for x in local_backbones):raise ValueError('Backbone keys differ')
    shared=[{k:v for k,v in state.items() if not is_local_block(k,blocks)} for state in local_backbones]
    avg=weighted_average(shared,weights)
    return {k:(v if is_local_block(k,blocks) else avg[k]) for k,v in previous_global.items()}
