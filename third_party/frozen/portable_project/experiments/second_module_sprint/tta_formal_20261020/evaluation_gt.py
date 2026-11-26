"""Evaluation only. Narrow, documented VOC20 raw-label compatibility.

Never imported by worker.py/crop_method.py. Other seven tasks retain the exact
old config/constructor protocol checks. No manifest flag is changed.
"""
import ast
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from artifact_io import sha


def reduce_zero(raw):
    g = np.asarray(raw, dtype=np.int64).copy()
    g[g == 0] = 255
    g -= 1
    g[g == 254] = 255
    return g


@lru_cache(maxsize=16)
def config_protocol(bundle, dataset):
    from mmengine.config import Config
    cfg = Config.fromfile(Path(bundle) / 'vendor/activesam_v2/configs' / f'cfg_{dataset}.py')
    ds = cfg.test_dataloader.dataset
    annot = [x for x in ds.pipeline if x.get('type') == 'LoadAnnotations']
    if len(annot) != 1:
        raise ValueError('ONE_FROZEN_LOAD_ANNOTATIONS_REQUIRED')
    tree = ast.parse((Path(bundle) / 'vendor/activesam_v2/activesam/datasets.py').read_text(encoding='utf-8'))
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == ds.type), None)
    values = []
    if cls:
        for call in ast.walk(cls):
            if isinstance(call, ast.Call):
                for kw in call.keywords:
                    if kw.arg == 'reduce_zero_label':
                        if not isinstance(kw.value, ast.Constant) or not isinstance(kw.value.value, bool):
                            raise ValueError('NON_LITERAL_DATASET_REDUCE_DEFAULT')
                        values.append(kw.value.value)
    if len(values) > 1:
        raise ValueError('AMBIGUOUS_DATASET_REDUCE_DEFAULT')
    default = ds.get('reduce_zero_label', values[0] if values else None)
    explicit = annot[0].get('reduce_zero_label', None)
    if dataset == 'voc20':
        # User-confirmed DEV800 raw0=ignore/raw1..20=class0..19. This is an
        # evaluation adapter only, NOT an inference/config/source modification.
        return dict(reduce=True, exception='VOC20_DEV800_RAW_0_IGNORE_1_TO_20',
                    dataset_default=default, transform_explicit=explicit)
    if explicit is not None:
        if default is not None and bool(default) != bool(explicit):
            raise ValueError('DATASET_TRANSFORM_REDUCE_DISAGREEMENT')
        reduce = bool(explicit)
    elif default is not None:
        reduce = bool(default)
    elif dataset in ('voc21', 'coco_object', 'coco_stuff164k', 'city_scapes'):
        reduce = False
    else:
        raise ValueError('UNRESOLVED_DATASET_REDUCE_DEFAULT')
    return dict(reduce=reduce, exception=None, dataset_default=default, transform_explicit=explicit)


def load_gt(row, shape, bundle):
    protocol = config_protocol(str(bundle), row['dataset'])
    if bool(row['reduce_zero_label']) != protocol['reduce']:
        raise ValueError('MANIFEST_MAPPING_DIFFERS_FROM_VERIFIED_PROTOCOL')
    if row['dataset'] == 'voc20' and (row['num_classes'] != 20 or row['ignore_index'] != 255):
        raise ValueError('VOC20_RAW_PROTOCOL_IDENTITY_MISMATCH')
    if sha(row['gt_path']) != row['gt_sha256'].lower():
        raise ValueError('GT_SHA256_MISMATCH')
    with Image.open(row['gt_path']) as im:
        raw = np.asarray(im)
    if raw.ndim != 2 or raw.shape != tuple(shape):
        raise ValueError('GT_NOT_ORIGINAL_RESOLUTION_LABEL_MAP')
    if row['dataset'] == 'voc20' and not np.isin(raw, np.r_[np.arange(21), 255]).all():
        raise ValueError('VOC20_NOT_THE_RAW_0_TO_20_LABEL_ENCODING')
    g = reduce_zero(raw) if protocol['reduce'] else raw.astype(np.int64)
    valid = g[g != int(row['ignore_index'])]
    if valid.size and (valid.min() < 0 or valid.max() >= int(row['num_classes'])):
        raise ValueError('GT_CLASS_OUTSIDE_FROZEN_VOCABULARY')
    return g
