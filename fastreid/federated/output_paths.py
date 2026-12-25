"""Allocate unique output paths without overwriting existing experiments."""
import json
from pathlib import Path


def reserve_run_directory(path):
    requested = Path(path).expanduser()
    requested.parent.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        candidate = requested if index == 1 else requested.with_name('{}__run{:02d}'.format(requested.name, index))
        try:
            candidate.mkdir()
        except FileExistsError:
            index += 1
            continue
        return candidate


def write_unique_json(path, value, allow_nan=False):
    requested = Path(path).expanduser()
    requested.parent.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        candidate = requested if index == 1 else requested.with_name('{}__run{:02d}{}'.format(requested.stem, index, requested.suffix))
        try:
            with candidate.open('x') as handle:
                json.dump(value, handle, indent=2, allow_nan=allow_nan)
        except FileExistsError:
            index += 1
            continue
        return candidate
