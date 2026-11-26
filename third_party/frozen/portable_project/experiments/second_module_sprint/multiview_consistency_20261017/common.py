"""Small immutable-output utilities; no model or GT imports."""
import hashlib
import json
from pathlib import Path

DATASETS = ('voc21', 'context60', 'coco_object', 'voc20', 'context59',
            'coco_stuff164k', 'city_scapes', 'ade20k')
BACKGROUND = {'voc21': 0, 'context60': 0, 'coco_object': 0}
HERE = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def identity(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def publish(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Resuming an identical manifest is allowed; existing results are never rewritten.
    if path.exists():
        if load(path) != value:
            raise RuntimeError(f'EXISTING_OUTPUT_DIFFERS: {path}')
        return
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def cohort_identity(rows):
    return identity(sorted((r['dataset'], r['image_sha256'].lower()) for r in rows))


def select_smoke(rows):
    """Two per dataset selected by RGB SHA only, not GT or prior performance."""
    result = []
    for ds in DATASETS:
        group = sorted((dict(r, index=i) for i, r in enumerate(rows) if r['dataset'] == ds),
                       key=lambda r: hashlib.sha256(('mv-smoke-v1:' + r['image_sha256']).encode()).hexdigest())
        result.extend(group[:2])
    return result
