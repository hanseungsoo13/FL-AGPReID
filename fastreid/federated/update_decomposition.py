"""Coordinate and layer operations shared by update analyses and aggregation."""
import torch


def split_update(a, b, wa, wb):
    same = ((a > 0) & (b > 0)) | ((a < 0) & (b < 0))
    conflict = ((a > 0) & (b < 0)) | ((a < 0) & (b > 0))
    u = a * wa + b * wb
    return torch.where(same, u, torch.zeros_like(u)), torch.where(conflict, u, torch.zeros_like(u)), torch.where(~(same | conflict), u, torch.zeros_like(u))


def layer_name(key):
    bits = key.split('.')
    return '.'.join(bits[:2]) if bits[0] == 'blocks' else bits[0]
