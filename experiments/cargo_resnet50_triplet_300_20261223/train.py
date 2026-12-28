"""Run the shared MEDA trainer with CARGO camera or view clients."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT.parent / 'MEDA'))
import agreid_meda

_original_load_splits = agreid_meda.load_splits


def load_splits(root, dataset='agreidv2', client_grouping='camera'):
    if dataset != 'cargo' or client_grouping != 'view':
        return _original_load_splits(root, dataset, client_grouping)
    cameras, query, gallery = _original_load_splits(root, dataset, 'camera')
    groups = {'A': [], 'G': []}
    for camera, records in cameras.items():
        groups['A' if camera < 5 else 'G'].extend(records)
    if not all(groups.values()):
        raise ValueError('Both CARGO views must contain training images')
    return groups, query, gallery


if __name__ == '__main__':
    agreid_meda.load_splits = load_splits
    agreid_meda.main()
