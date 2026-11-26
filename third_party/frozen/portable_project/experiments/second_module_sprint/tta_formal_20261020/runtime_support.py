"""Immutable storage and checked reuse of the sealed multiview runtime."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import uuid

import numpy as np

HERE = Path(__file__).resolve().parent
DATASETS = ('voc21','context60','coco_object','voc20','context59','coco_stuff164k','city_scapes','ade20k')
COUNTS = dict(zip(DATASETS,(1449,5105,5000,1449,5105,5000,500,2000)))
BACKGROUND = {'voc21':0,'context60':0,'coco_object':0}
CODE_FILES = ('tta.py','runtime_support.py','worker.py')
CONTRACT_SHA256='dd2c17f520bc70ac63562b8975631573898e0e85a22d7146f66403485f81b36d'
ORIGINAL_HASHES={
    'common.py':'2d16039cda15144bbfa0b0bb4d12843c57bc22c5a508b7c007d8c09d086aca71',
    'method.py':'abd8e28a5a3c3d14f80c4d998b9a0d6c676b1cb77670f7958ad4730e5fea8ed4',
    'worker.py':'d96c401035a59fa56b84d06bdc1904a2f5c4682e05f870239cc81906612d9910'}
PROCESSOR_SHA256='271f25b2d72d4b37579e354a75a52ec96393bb87fe32e1272db3cc2f1e5cee03'
CROP_METHOD_SHA256='64ab7c713940bbe503e88b6e2573962faffc1a1da81068d2584eb0c6ed7ca4a8'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()

def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def identity(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def array_sha(value):return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()

def _commit_new(temp,target):
    # Hard-link is atomic and refuses an existing destination (unlike replace).
    os.link(temp,target)
    Path(temp).unlink()  # Only the newly-created duplicate temporary link.

def publish(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if load(path)!=value:raise RuntimeError('EXISTING_OUTPUT_DIFFERS:'+str(path))
        return
    temp=path.with_name(path.name+'.tmp.'+uuid.uuid4().hex)
    with temp.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    _commit_new(temp,path)

def save_npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    temp=path.with_name(path.name+'.tmp.'+uuid.uuid4().hex)
    with temp.open('xb') as f:
        np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    _commit_new(temp,path)

def import_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module)
    return module

def sealed_worker(paths):
    old=Path(paths['original_source_root'])
    saved={n:sys.modules.pop(n,None) for n in ('common','method')}
    sys.path.insert(0,str(old))
    try:return import_file('_tta_sealed_worker',old/'worker.py')
    finally:
        sys.path.remove(str(old))
        for name,value in saved.items():
            sys.modules.pop(name,None)
            if value is not None:sys.modules[name]=value

def code_binding():return {name:sha(HERE/name) for name in CODE_FILES}

def verify_source(paths,binding=None):
    if sha(paths['contract_path'])!=CONTRACT_SHA256:raise ValueError('SEALED_INPUT_CONTRACT_CHANGED')
    contract=load(paths['contract_path']);bundle=Path(paths['bundle_root'])
    checked=dict(contract['files'])
    for spec in contract['datasets'].values():
        for name,digest in spec['files'].items():
            if name in checked and checked[name]!=digest:raise ValueError('CONTRADICTORY_SEALED_SOURCE_HASH')
            checked[name]=digest
    checked['vendor/activesam_v2/sam3/model/sam3_image_processor.py']=PROCESSOR_SHA256
    for name,digest in checked.items():
        if sha(bundle/name)!=digest:raise ValueError('FROZEN_SOURCE_HASH_CHANGED:'+name)
    assets={key:sha(paths[key]) for key in ('checkpoint','wrapper')}
    for key,digest in assets.items():
        if digest!=contract[key+'_sha256']:raise ValueError('FROZEN_ASSET_CHANGED:'+key)
    original={name:sha(Path(paths['original_source_root'])/name) for name in ('common.py','method.py','worker.py')}
    if original!=ORIGINAL_HASHES:raise ValueError('SEALED_MULTIVIEW_RUNTIME_CHANGED')
    if sha(paths['historical_crop_method'])!=CROP_METHOD_SHA256:raise ValueError('SEALED_RANDOM_CROP_SELECTOR_CHANGED')
    result=dict(contract_sha256=sha(paths['contract_path']),files=checked,assets=assets,
                original_runtime_sha256=original,code_sha256=code_binding(),
                historical_crop_method_sha256=sha(paths['historical_crop_method']),
                runtime_adapters=dict(mmcv_compat_sha256=sha(paths['mmcv_compat']) if paths.get('mmcv_compat') else None,
                    windows_image_import_guard=bool(paths.get('windows_image_import_guard')),
                    allow_postinit_contract_rebind=paths.get('allow_postinit_contract_rebind') is True))
    if binding is not None and binding!=result:raise ValueError('PREPARED_SOURCE_BINDING_CHANGED')
    return contract,result

def validate_row(row):
    if set(row)!={'dataset','dataset_index','task_id','rgb_path','image_sha256','image_hw'}:
        raise ValueError('EXACT_RGB_ONLY_ROW_REQUIRED')
    if row['dataset'] not in DATASETS or row['task_id']!=f"{row['dataset']}_{row['dataset_index']:06d}":
        raise ValueError('TASK_IDENTITY_INVALID')
    if len(row['image_sha256'])!=64 or len(row['image_hw'])!=2:raise ValueError('RGB_IDENTITY_INVALID')

def verified_receipt(root,row,job_identity):
    path=Path(root)/'receipts'/(row['task_id']+'.json')
    if not path.exists():return None
    receipt=load(path)
    if receipt.get('complete') is not True or receipt.get('job_identity')!=job_identity or receipt.get('row')!=row:
        raise ValueError('RESUME_RECEIPT_IDENTITY_MISMATCH:'+str(path))
    run=Path(receipt['run_dir'])
    if not run.resolve().is_relative_to(Path(root).resolve()):raise ValueError('RECEIPT_ESCAPES_RUN_ROOT')
    if sha(run/'run.json')!=receipt['run_json_sha256'] or sha(run/'predictions.npz')!=receipt['predictions_sha256']:
        raise ValueError('RESUME_ARTIFACT_HASH_MISMATCH')
    status=load(run/'run.json')
    if status.get('complete') is not True or status.get('job_identity')!=job_identity or status.get('row')!=row:
        raise ValueError('RESUME_RUN_IDENTITY_MISMATCH')
    return receipt

def require_empty_cuda_import():
    """CPU preparation may import torch but must not initialize CUDA."""
    torch=sys.modules.get('torch')
    if torch is not None and torch.cuda.is_initialized():raise RuntimeError('CPU_PREPARATION_INITIALIZED_CUDA')
