#!/usr/bin/env python3
"""Extend the existing common-ID manifest to all official test images."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastreid.federated.data import cargo_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-manifest', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    with open(args.base_manifest) as f:
        original = json.load(f)['samples']
    seen = {os.path.basename(x['path']): (int(x['id']), int(x['camera']), x['view']) for x in original}
    if len(seen) != len(original):
        raise ValueError('Base manifest contains duplicate filenames')
    root = Path(os.path.expanduser(args.data_root))
    items = sorted(cargo_split(root / 'query') + cargo_split(root / 'gallery'))
    appended = []
    for path, pid, camera, view in items:
        name = os.path.basename(path)
        metadata = (int(pid), int(camera), view)
        if name in seen:
            if seen[name] != metadata:
                raise ValueError('Conflicting metadata: ' + name)
        else:
            seen[name] = metadata
            appended.append({'path': path, 'id': int(pid), 'camera': int(camera), 'view': view})
    result = {'split': 'official test query + gallery, unique filenames',
              'base_images': len(original), 'added_images': len(appended),
              'samples': original + appended}
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(result, f, ensure_ascii=False)
    print('Base:', len(original), 'added:', len(appended), 'total:', len(result['samples']), flush=True)


if __name__ == '__main__':
    main()
