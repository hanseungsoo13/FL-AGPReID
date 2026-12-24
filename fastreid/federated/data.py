"""Dataset adapters shared by the federated training and evaluation tools."""
import os
import re
from pathlib import Path
from fastreid.data.datasets.agreidv2 import read_split


def cargo_split(path):
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError('CARGO split missing: {}'.format(path))
    items = []
    for image in sorted(path.glob('Cam*/*.jpg')):
        match = re.fullmatch(r'Cam(\d+)_[^_]+_(\d+)_[^/]+\.jpg', image.name)
        if not match:
            raise ValueError('Unexpected CARGO filename: {}'.format(image))
        camera, pid = map(int, match.groups())
        if not 1 <= camera <= 13:
            raise ValueError('Unexpected CARGO camera: {}'.format(camera))
        items.append((str(image), pid, camera - 1, 'Aerial' if camera <= 5 else 'Ground'))
    if not items:
        raise ValueError('No CARGO images in {}'.format(path))
    return items



def cp2108_split(root, split):
    """Read the official split lists, preserving dataset camera and identity IDs."""
    root = Path(root)
    items = []
    for line in (root / (split + '.txt')).read_text().splitlines():
        relative = line.strip()
        if not relative:
            continue
        path = root / 'images_v100' / relative
        fields = path.name.split('_')
        if len(fields) < 4 or not fields[0].isdigit() or not fields[1].isdigit():
            raise ValueError('Unexpected CP2108 filename: {}'.format(relative))
        pid, camera = int(fields[0]), int(fields[1])
        if not 1 <= camera <= 39 or path.parent.name != str(pid):
            raise ValueError('Unexpected CP2108 identity/camera: {}'.format(relative))
        items.append((str(path), pid, camera - 1, 'Ground' if camera < 23 else 'Aerial'))
    if not items:
        raise ValueError('No CP2108 images in {}'.format(split))
    return items


def load_data(settings):
    root = Path(os.path.expanduser(settings['DATA_ROOT']))
    if settings['DATASET'] == 'agreidv2':
        train, query, gallery = [read_split(root / part) for part in ('train_all', 'query', 'gallery')]
        test_ids = {x[1] for x in query + gallery}
        train = [x for x in train if x[1] not in test_ids]
    elif settings['DATASET'] == 'cp2108':
        train, query, gallery = [cp2108_split(root, part) for part in ('train', 'query', 'gallery')]
        if {x[1] for x in train} & {x[1] for x in query + gallery}:
            raise ValueError('CP2108 train/test IDs overlap')
    elif settings['DATASET'] == 'cargo':
        train, query, gallery = [cargo_split(root / part) for part in ('train', 'query', 'gallery')]
    else:
        raise ValueError('Unknown DATASET {}'.format(settings['DATASET']))
    if not train:
        raise ValueError('No training data remains')
    return train, query, gallery


def camera_label(camera, dataset):
    """Restore each dataset's original camera numbering for reports and clients."""
    if dataset not in ('cargo', 'agreidv2', 'cp2108'):
        raise ValueError('Unsupported dataset: {}'.format(dataset))
    return 'Cam{}'.format(camera + 1 if dataset in ('cargo', 'cp2108') else camera)


def camera_clients(items, dataset='cargo'):
    """Group samples using camera identifiers native to the dataset."""
    groups = {}
    for item in items:
        groups.setdefault(item[2], []).append(item)
    if not groups:
        raise ValueError('No camera training samples')
    return {camera_label(camera, dataset): groups[camera] for camera in sorted(groups)}


def split_clients(items, dataset, client_split):
    """Partition samples while preserving the existing camera/view ordering."""
    if client_split == 'camera':
        return camera_clients(items, dataset)
    if client_split == 'view':
        return {view: [item for item in items if item[3] == view]
                for view in ('Aerial', 'Ground')}
    raise ValueError('CLIENT_SPLIT must be view or camera')


def camera_view(camera, dataset):
    """Return the existing dataset view label from its internal camera ID."""
    if dataset == 'agreidv2':
        if camera not in (0, 2, 3):
            raise ValueError('Unknown AG-ReID camera: {}'.format(camera))
        return 'Aerial' if camera == 0 else 'Ground'
    if dataset == 'cargo':
        if not 0 <= camera < 13:
            raise ValueError('Unknown CARGO camera: {}'.format(camera))
        return 'Aerial' if camera < 5 else 'Ground'
    if dataset == 'cp2108':
        if not 0 <= camera < 39:
            raise ValueError('Unknown CP2108 camera: {}'.format(camera))
        return 'Ground' if camera < 22 else 'Aerial'
    raise ValueError('Unsupported dataset: {}'.format(dataset))
