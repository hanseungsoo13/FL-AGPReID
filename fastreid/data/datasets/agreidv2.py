"""AG-ReID.v2 tracklet loader for FastReID."""
import os
import random
import re
from pathlib import Path

from . import DATASET_REGISTRY
from .bases import ImageDataset

_PATTERN = re.compile(r'^P(\d+)T\d+A\d+C(\d+)F\d+Z?\.jpg$', re.IGNORECASE)
# The supplied official protocol lists identify C0 as aerial, C2 as wearable,
# and C3 as CCTV. Preserve camera IDs for same-camera exclusion.
_VIEWS = {0: 'Aerial', 2: 'Ground', 3: 'Ground'}


def read_split(directory):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(str(directory))
    items = []
    for path in sorted(directory.glob('*/*.jpg')):
        match = _PATTERN.fullmatch(path.name)
        if not match:
            raise ValueError('Unrecognized AG-ReID image name: {}'.format(path))
        pid, camera = map(int, match.groups())
        if camera not in _VIEWS:
            raise ValueError('Unknown AG-ReID camera {}: {}'.format(camera, path))
        items.append((str(path), pid, camera, _VIEWS[camera]))
    if not items:
        raise ValueError('No images found in {}'.format(directory))
    return items


def split_train_ids(items, val_fraction=0.2, seed=42, toy_ids=None):
    if not 0 <= val_fraction < 1:
        raise ValueError('val_fraction must be at least 0 and less than 1')
    ids = sorted({item[1] for item in items})
    random.Random(seed).shuffle(ids)
    if toy_ids is not None:
        ids = ids[:toy_ids]
    if not ids:
        raise ValueError('At least one identity is required')
    if val_fraction == 0:
        selected = set(ids)
        return [x for x in items if x[1] in selected], []
    if len(ids) < 2:
        raise ValueError('At least two identities are required')
    nval = max(1, min(len(ids) - 1, round(len(ids) * val_fraction)))
    val_ids, train_ids = set(ids[:nval]), set(ids[nval:])
    return ([x for x in items if x[1] in train_ids],
            [x for x in items if x[1] in val_ids])


@DATASET_REGISTRY.register()
class AGReIDV2(ImageDataset):
    dataset_name = 'agreidv2'

    def __init__(self, root='datasets', **kwargs):
        base = Path(os.environ.get('AGREIDV2_ROOT', str(Path(root) / 'AG-ReID_v2' / 'AG-ReID.v2')))
        query = read_split(base / 'query')
        gallery = read_split(base / 'gallery')
        test_ids = {item[1] for item in query + gallery}
        train = [item for item in read_split(base / 'train_all') if item[1] not in test_ids]
        if not train:
            raise ValueError('No training identities remain after excluding test identities')
        super().__init__(train, query, gallery, **kwargs)
