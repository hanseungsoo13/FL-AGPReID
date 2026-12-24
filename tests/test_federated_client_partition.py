"""Keep camera and view partitions identical to the original trainer."""
import pytest
from fastreid.federated.data import split_clients


@pytest.fixture
def samples():
    return [('a', 1, 0, 'Aerial'), ('b', 1, 2, 'Ground'),
            ('c', 2, 3, 'Ground'), ('d', 2, 0, 'Aerial')]


def test_camera_partition_preserves_camera_order_and_sample_order(samples):
    result = split_clients(samples, 'agreidv2', 'camera')
    assert list(result) == ['Cam0', 'Cam2', 'Cam3']
    assert result['Cam0'] == [samples[0], samples[3]]
    assert result['Cam2'] == [samples[1]]


def test_view_partition_preserves_sample_order(samples):
    assert split_clients(samples, 'agreidv2', 'view') == {
        'Aerial': [samples[0], samples[3]], 'Ground': [samples[1], samples[2]]}


def test_view_partition_retains_empty_view_like_legacy(samples):
    result = split_clients(samples[:1], 'agreidv2', 'view')
    assert result['Ground'] == []


def test_unknown_partition_fails(samples):
    with pytest.raises(ValueError, match='CLIENT_SPLIT'):
        split_clients(samples, 'agreidv2', 'region')


def test_resnet_reuses_cargo_camera_and_view_partition(tmp_path):
    from fastreid.federated.resnet50_fedavg import load_splits
    for split in ('train', 'query', 'gallery'):
        for camera in (1, 6):
            folder = tmp_path / split / 'Cam{}'.format(camera)
            folder.mkdir(parents=True)
            (folder / 'Cam{}_x_1_image.jpg'.format(camera)).touch()
    camera, _, _ = load_splits(tmp_path, 'cargo', 'camera')
    views, _, _ = load_splits(tmp_path, 'cargo', 'view')
    assert list(camera) == [0, 5]
    assert views == {'A': camera[0], 'G': camera[5]}


def test_resnet_reuses_cp2108_camera_and_view_partition(tmp_path):
    from fastreid.federated.resnet50_fedavg import load_splits
    (tmp_path / 'train.txt').write_text('1/1_1_a_b.jpg\n1/1_23_a_b.jpg\n')
    (tmp_path / 'query.txt').write_text('2/2_1_a_b.jpg\n')
    (tmp_path / 'gallery.txt').write_text('2/2_23_a_b.jpg\n')
    camera, query, gallery = load_splits(tmp_path, 'cp2108', 'camera')
    views, _, _ = load_splits(tmp_path, 'cp2108', 'view')
    assert list(camera) == [0, 22]
    assert views == {'G': camera[0], 'A': camera[22]}
    assert query[0][2] == 0 and gallery[0][2] == 22
