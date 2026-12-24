"""Read legacy federated checkpoints without changing their state or format."""
import torch


def load_checkpoint(path, expected=None):
    checkpoint = torch.load(str(path), map_location='cpu')
    if not isinstance(checkpoint, dict):
        raise ValueError('Unsupported federated checkpoint')
    if {'round', 'settings', 'global_backbone', 'clients'}.issubset(checkpoint):
        kind = 'fastreid'
    elif {'round', 'config', 'model', 'heads'}.issubset(checkpoint):
        kind = 'resnet'
    else:
        raise ValueError('Unsupported federated checkpoint')
    if expected is not None and kind != expected:
        raise ValueError('Expected {} checkpoint, got {}'.format(expected, kind))
    return kind, checkpoint
