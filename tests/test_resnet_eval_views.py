import pytest
from tools.eval_resnet50_fedavg import with_views


def test_cp2108_view_uses_zero_based_camera_ids():
    records = [('a', 1, 0), ('b', 1, 21), ('c', 1, 22), ('d', 1, 38)]
    assert [r[3] for r in with_views(records, 'cp2108')] == ['Ground', 'Ground', 'Aerial', 'Aerial']


def test_unknown_dataset_is_rejected():
    with pytest.raises(ValueError, match='Unsupported'):
        with_views([], 'unknown')
