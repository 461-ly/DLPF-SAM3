"""Small immutable artifact helpers for the isolated TTA evaluation."""
import hashlib
import json
from pathlib import Path

DATASETS = ('voc21', 'context60', 'coco_object', 'voc20', 'context59',
            'coco_stuff164k', 'city_scapes', 'ade20k')
COUNTS = dict(zip(DATASETS, (1449, 5105, 5000, 1449, 5105, 5000, 500, 2000)))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def publish(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if load(path) != value:
            raise RuntimeError(f'IMMUTABLE_OUTPUT_DIFFERS: {path}')
        return
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def new_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)
