"""Shared identity and immutable storage for the CPE-only Full8 comparison."""
from __future__ import annotations
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parent
PROJECT = PACKAGE / 'portable_project'
EXP = PROJECT / 'experiments/cpe_simplification_20261110'
TTA = PROJECT / 'experiments/second_module_sprint/tta_formal_20261020'
METHOD = PROJECT / 'experiments/description_relation_context_20261112'
sys.path[:0] = [str(METHOD), str(EXP), str(TTA), str(EXP / 'dev800_validation')]
from runtime_support import DATASETS, COUNTS, sha, identity, load, publish, save_npz, verify_source

ARMS = ('M0', 'M1', 'M2', 'M3', 'M4')
KEYS = set(ARMS)
TOP4 = ('city_scapes', 'context59', 'voc21', 'ade20k')
REMAINING4 = tuple(dataset for dataset in DATASETS if dataset not in TOP4)
FOUR_DATASET_SCOPES = {'top4': TOP4, 'remaining4': REMAINING4}
SCHEMA = 'SPE_K3_MODULE_ABLATION_V1'

def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))

def runtime_paths(checkpoint):
    original = PROJECT / 'experiments/second_module_sprint/multiview_consistency_20261017'
    return dict(bundle_root=str(PROJECT / 'server_experiments/activesam_v2_abcd'),
        checkpoint=str(Path(checkpoint).expanduser().absolute()), wrapper=str(PROJECT / 'run_turing_fp16.py'),
        contract_path=str(original / 'input_contract.json'), original_source_root=str(original),
        mmcv_compat=str(PROJECT / 'mmcv_ops_compat.py'), windows_image_import_guard=False,
        allow_postinit_contract_rebind=False,
        historical_crop_method=str(PROJECT / 'experiments/second_module_sprint/crop_selection_ablation_20261018/crop_method.py'))

def verify_package():
    lock = load(PACKAGE / 'PACKAGE_SHA256.json')
    for name, expected in lock['files'].items():
        path = (PACKAGE / name).resolve(strict=True)
        if not path.is_relative_to(PACKAGE) or sha(path) != expected:
            raise ValueError('PACKAGE_SOURCE_CHANGED:' + name)
    return lock

def expected_counts(reg):
    scope=reg.get('scope_id');groups=reg.get('datasets',{})
    if scope in FOUR_DATASET_SCOPES:
        tasks = FOUR_DATASET_SCOPES[scope]
        if set(groups) != set(tasks) or reg.get('formal_full8') is not False:
            raise ValueError(f'{scope.upper()}_SCOPE_CHANGED')
        return {d: COUNTS[d] for d in tasks}
    if scope=='full8':
        if reg.get('formal_full8') is not True or reg.get('full8_explicitly_authorized') is not True or set(groups)!=set(DATASETS):raise ValueError('FULL8_NOT_AUTHORIZED_OR_INCOMPLETE')
        return dict(COUNTS)
    if scope=='dev800':
        if set(groups)!=set(DATASETS) or reg.get('formal_full8') is not False:raise ValueError('DEV800_SCOPE_CHANGED')
        return {d:100 for d in DATASETS}
    if scope=='smoke':
        if not groups or not set(groups).issubset(DATASETS) or reg.get('formal_full8') is not False:raise ValueError('SMOKE_SCOPE_CHANGED')
        return {d:len(g['rows']) for d,g in groups.items()}
    raise ValueError('UNKNOWN_REGISTERED_SCOPE')

def registration(path, *, sources=True):
    path = Path(path).resolve(strict=True)
    reg = load(path)
    if reg.get('schema') != SCHEMA or reg.get('arms') != list(ARMS):
        raise ValueError('REGISTRATION_SCHEMA_OR_ARMS')
    counts=expected_counts(reg)
    from runtime_support import validate_row
    for ds,count in counts.items():
        rows = reg['datasets'][ds]['rows']
        if len(rows) != count or len({r['task_id'] for r in rows}) != count:
            raise ValueError('FULL8_COUNT_OR_DUPLICATE:' + ds)
        for row in rows:
            validate_row(row)
            if row['dataset'] != ds:
                raise ValueError('REGISTERED_DATASET_MISMATCH')
    if sources:
        for name, expected in reg['source_files'].items():
            if sha(path.parent / name) != expected:
                raise ValueError('REGISTERED_SOURCE_CHANGED:' + name)
    return reg

def inspect_dataset(reg_path, ds, *, deep=True, reg=None):
    """Existing results are validated and skipped before constructing any model."""
    import numpy as np
    reg_path = Path(reg_path)
    reg = registration(reg_path, sources=False) if reg is None else reg
    folder = reg_path.parent / 'predictions' / ds
    rows = reg['datasets'][ds]['rows']
    ident_path = folder / 'identity.json'
    ident = load(ident_path) if ident_path.exists() else None
    if ident is not None:
        verify_context_cache(reg_path,ds,ident)
        expected = dict(registration_sha256=sha(reg_path), source_binding=reg['source_binding'],
            runtime_paths=reg['runtime_paths'], arms=list(ARMS), AWM_frozen=True, ECD=False,
            inference_GT_read=False)
        if any(ident.get(k) != v for k, v in expected.items()):
            raise ValueError('RESUME_IDENTITY_CHANGED:' + ds)
        names = ident['class_names']
        if names != reg['class_names'][ds]:
            raise ValueError('RESUME_CLASS_ORDER_CHANGED:' + ds)
    done = set()
    allowed = {'identity.json'} | {r['task_id'] + s for r in rows for s in ('.json', '.npz')}
    if folder.exists():
        for p in folder.iterdir():
            if p.suffix in ('.json', '.npz') and p.name not in allowed:
                raise ValueError('UNREGISTERED_PREDICTION:' + str(p))
    for row in rows:
        receipt, pred = folder / (row['task_id'] + '.json'), folder / (row['task_id'] + '.npz')
        if not receipt.exists() and not pred.exists():
            continue
        if not receipt.is_file() or not pred.is_file() or ident is None:
            raise ValueError('ORPHAN_ARTIFACT_PRESERVED:' + row['task_id'])
        r = load(receipt)
        if (r.get('row') != row or r.get('identity_sha256') != sha(ident_path)
                or r.get('GT_USED_IN_INFERENCE') is not False or r.get('complete') is not True):
            raise ValueError('INVALID_RESUME_RECEIPT:' + row['task_id'])
        if deep:
            if sha(pred) != r.get('prediction_file_sha256'):
                raise ValueError('PREDICTION_FILE_CHANGED:' + row['task_id'])
            with np.load(pred, allow_pickle=False) as z:
                if set(z.files) != KEYS or set(r.get('prediction_sha256', {})) != KEYS:
                    raise ValueError('PREDICTION_KEYS_CHANGED')
                for k in KEYS:
                    y = z[k]
                    if (y.dtype != np.uint16 or list(y.shape) != row['image_hw']
                            or np.any(y >= len(names)) or sha_array(y) != r['prediction_sha256'][k]):
                        raise ValueError('INVALID_PREDICTION:' + row['task_id'] + ':' + k)
        done.add(row['task_id'])
    return done

def verify_context_cache(reg_path,ds,ident=None):
    import hashlib
    root=Path(reg_path).parent
    if ident is None:ident=load(root/'predictions'/ds/'identity.json')
    folder=root/'context_banks'/ds;meta=load(folder/'receipt.json')
    digest=sha(folder/'bank.npz')
    h=lambda v:hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if digest!=meta['bank_sha256'] or h(meta['source_spec'])!=meta['source_spec_sha256'] or meta['source_spec']['registration_sha256']!=sha(reg_path):raise ValueError('STATIC_CONTEXT_CACHE_SOURCE_OR_SHA_CHANGED:'+ds)
    want=h(dict(spec=meta['source_spec_sha256'],bank_sha256=digest))
    if ident['variant_metadata'].get('source_text_sha256')!=want:raise ValueError('CONTEXT_CACHE_NOT_BOUND_TO_PREDICTIONS:'+ds)

def sha_array(value):
    from runtime_support import array_sha
    return array_sha(value)

@contextmanager
def exclusive_lock(path):
    from a10_bootstrap import lease
    with lease(path):yield
