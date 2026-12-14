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


def load_data(settings):
    root = Path(os.path.expanduser(settings['DATA_ROOT']))
    if settings['DATASET'] == 'agreidv2':
        train, query, gallery = [read_split(root / part) for part in ('train_all', 'query', 'gallery')]
        test_ids = {x[1] for x in query + gallery}
        train = [x for x in train if x[1] not in test_ids]
    elif settings['DATASET'] == 'cargo':
        train, query, gallery = [cargo_split(root / part) for part in ('train', 'query', 'gallery')]
    else:
        raise ValueError('Unknown DATASET {}'.format(settings['DATASET']))
    if not train:
        raise ValueError('No training data remains')
    return train, query, gallery
