"""RGB-only paired local CPE interventions; never changes frozen source files."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import ExitStack
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid
from unittest.mock import patch

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
TTA = EXPERIMENTS / 'second_module_sprint/tta_formal_20261020'
sys.path.insert(0, str(TTA))
from runtime_support import array_sha, verify_source
from tta import labels

LOCAL = EXPERIMENTS / 'second_module_sprint/multiview_consistency_20261017/local_paths.json'
SOURCE = EXPERIMENTS / 'cpe_wordnet_sense_20261105'
DATASETS = ('voc21', 'context60', 'coco_object', 'voc20', 'context59', 'coco_stuff164k', 'city_scapes', 'ade20k')
ARMS = ('original', 'role_context', 'role_hypernyms')
REGISTRATION = HERE / 'registration_memory_io.json'

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp.'+uuid.uuid4().hex)
    try:
        with temp.open('x', encoding='utf8') as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.link(temp, path)
    finally:
        if temp.exists():temp.unlink()

def prepare():
    local = read(LOCAL)
    original = read(SOURCE / 'rgb_plan.json')
    senses = read(SOURCE / 'sense_plan.json')
    paths, binding = original['original_runtime_paths'], senses['runtime_binding']
    verify_source(paths, binding)
    roster = read(local['rgb_manifest'])
    root = Path(local['evidence_root'])
    groups, exclusions = {}, Counter()
    for ds in DATASETS:
        eligible = []
        for index, row in enumerate(roster):
            if row['dataset'] != ds:
                continue
            receipt_path = root / f'image_{index:03d}_{ds}_observed/run.json'
            if not receipt_path.is_file():
                exclusions['missing_memory_receipt'] += 1
                continue
            receipt = read(receipt_path)
            if (not receipt['complete'] or receipt['ECD_USED'] or receipt['GT_USED_IN_INFERENCE']
                or receipt['numeric_policy']['autocast_cuda_dtype'] != 'torch.float16'
                or receipt['image_identity']['image_sha256'] != row['image_sha256']):
                raise ValueError('HISTORICAL_MEMORY_RECEIPT_SOURCE_MISMATCH')
            if receipt['peak_allocated_cuda_bytes'] > 7.0 * 2**30:
                exclusions[ds + '_memory'] += 1
                continue
            image = root / row['rgb_path']
            with Image.open(image) as rgb:
                hw = [rgb.height, rgb.width]
            eligible.append((row['image_sha256'], index, image, hw, receipt['peak_allocated_cuda_bytes']))
        rows = []
        for digest, index, path, hw, peak in sorted(eligible)[:2]:
            if sha(path) != digest:
                raise ValueError('RGB_HASH_MISMATCH')
            rows.append(dict(dataset=ds, dataset_index=index, task_id=f'{ds}_{index:06d}',
                rgb_path=str(path), image_sha256=digest, image_hw=hw))
        groups[ds] = dict(rows=rows, eligible=len(eligible))
    if not all(len(x['rows']) == 2 for x in groups.values()):
        write(HERE / 'selection_blocked.json', dict(groups=groups, exclusions=exclusions))
        raise ValueError('NOT_ALL_EIGHT_TASKS_HAVE_TWO_MEMORY_QUALIFIED_ROWS')
    registration = dict(schema='CPE_ROLE_CONTEXT_PAIRED_V1', arms=list(ARMS), datasets=groups,
        runtime_paths=paths, source_binding=binding, bundle_root=local['bundle_root'],
        eval_manifest_path=local['evaluation_manifest'], rgb_manifest_sha256=sha(local['rgb_manifest']),
        sample_rule='Two lowest RGB SHA256 per task among historical FP16 capture peak <=7GiB; no GT/prediction quality selection',
        selected_using_gt=False, selected_using_prediction_quality=False,
        source_files={n: sha(HERE / n) for n in ('run_pilot.py', 'role_context.py', 'checkpoint_io.py')},
        checkpoint_io='Same SHA-verified weights via read-only original archive and private mmap storage; load_state_dict and all model computation unchanged',
        method=dict(role_context='A<-Q1,Q2; Q1<-A,Q2; Q2<-A,Q1. Replace original context with complementary same-class tokens.',
            role_hypernyms='Preserve exact native neighbor slots, replace WordNet slots by the same role-conditioned complementary tokens.',
            pooling='Original masked mean of language_embeds; original resizer; cosine-softmax across valid complements.',
            fallback='Deduplicate canonical texts, exclude current text, mask missing complement slots. No other-class substitution.',
            AWMs_selection_and_weights='unchanged', preview='unchanged without CPE',
            scope='CPE-only development experiment, no FGS/TGV and no TTA',
            acceptance='Small pilot cannot prove equivalence; consider expansion only if normal and fixed-set changes are not materially negative and no task has severe loss.',
            parameter_search=False), formal_full8=False, independent_validation=False)
    write(REGISTRATION, registration)
    print('REGISTERED', {k: [r['task_id'] for r in v['rows']] for k,v in groups.items()}, flush=True)

def observe(runtime, rgb, bundle, frozen_cache, *, enabled, collect_arrays=False):
    from activesam import segmentor
    from role_context import use_role_context
    torch, model = runtime.torch, runtime.model
    trace, current = [], None
    original_decode, original_select = model.decode_prompts, segmentor.select_prompts
    def decode(state, prompt_ids, maps, presence):
        nonlocal current
        current = prompt_ids
        before = len(trace)
        try:
            result = original_decode(state, prompt_ids, maps, presence)
        finally:
            current = None
        if model.tau <= 0:
            trace.extend(prompt_ids.tolist())
        elif len(trace) == before:
            raise ValueError('SURVIVOR_HOOK_MISSING')
        return result
    def select(encoder_out, keep):
        if current is None:
            raise ValueError('SURVIVOR_HOOK_OUTSIDE_ANCHOR')
        trace.extend(current[keep].tolist())
        return original_select(encoder_out, keep)
    previous_cache = model.text_encoder.cache
    old_bank, old_encoder = model.context, runtime.generator._encode_external
    try:
        model.text_encoder.cache = dict(frozen_cache)
        runtime.start_image()
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with ExitStack() as stack:
            stack.enter_context(patch.object(model, 'decode_prompts', decode))
            stack.enter_context(patch.object(segmentor, 'select_prompts', select))
            stack.enter_context(use_role_context(runtime.generator, bundle, enabled=enabled))
            if not enabled and (model.context is not old_bank or runtime.generator._encode_external != old_encoder):
                raise AssertionError('DISABLED_MODULE_CHANGED_ROUTING')
            score = runtime.generator(rgb, (rgb.height, rgb.width))
        torch.cuda.synchronize()
        inference_seconds = time.perf_counter() - start
        predictions, hashes, arrays = {}, {}, {}
        for key, tensor in (('anchor', score.baseline), ('awm', score.awm)):
            arr = tensor.detach().float().cpu().numpy()
            if arr.dtype != np.float32 or arr.shape != (len(runtime.names), rgb.height, rgb.width):
                raise ValueError('RESPONSE_DTYPE_OR_SHAPE')
            if not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 1:
                raise ValueError('RESPONSE_RANGE')
            predictions[key] = labels(arr, runtime.background).astype(np.uint16)
            hashes[key] = array_sha(arr)
            if collect_arrays:
                arrays[key] = arr.copy()
        detail = dict(scores_sha256=hashes, preview_active_classes=score.active.tolist(),
            full_resolution_survivor_prompts=trace, timing=score.runtime,
            seconds=time.perf_counter()-start, inference_seconds=inference_seconds,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
            disabled_exact_routing=not enabled, numeric_policy=runtime.numeric,
            full_image_encoder_calls=1, preview_image_encoder_calls=int(model.tau > 0))
        del score
        return predictions, detail, arrays
    finally:
        model.text_encoder.cache = previous_cache
        if model.context is not old_bank or runtime.generator._encode_external != old_encoder:
            raise AssertionError('CPE_CONTEXT_RESTORATION_FAILED')

def infer(dataset):
    from worker import FrozenRuntime, validate_job
    from role_context import build_role_context
    if os.environ.get('PYTHONHASHSEED') != '71821':
        raise ValueError('FROZEN_HASH_SEED_REQUIRED')
    registration_path = REGISTRATION
    reg = read(registration_path)
    for name, digest in reg['source_files'].items():
        if sha(HERE / name) != digest:
            raise ValueError('REGISTERED_SOURCE_CHANGED:' + name)
    rows = reg['datasets'][dataset]['rows']
    job = dict(schema='TTA_FORMAL_DATASET_JOB_V1', mode='native', model_lifetime='dataset',
        rows=rows, paths=reg['runtime_paths'], source_binding=reg['source_binding'], config_identity=sha(registration_path))
    validate_job(job)
    from checkpoint_io import checkpoint_mmap
    with checkpoint_mmap(reg['runtime_paths']['checkpoint'],reg['source_binding']['assets']['checkpoint']) as load_diagnostic:
        runtime = FrozenRuntime(job)
    if load_diagnostic['intercepted_calls'] != 1:
        raise ValueError('EXPECTED_EXACTLY_ONE_CHECKPOINT_LOAD')
    cache = dict(runtime.model.text_encoder.cache)
    start = time.perf_counter()
    bundles = {name: build_role_context(runtime.model, runtime.generator.selected_prompts,
        scope=scope, num_neighbors=runtime.actual['neighbor_tokens'])
        for name, scope in (('role_context','replace_all'),('role_hypernyms','replace_hypernyms'))}
    runtime.torch.cuda.synchronize()
    construction_seconds = time.perf_counter()-start
    folder = HERE / 'predictions' / dataset
    folder.mkdir(parents=True, exist_ok=True)
    identity_path = folder / 'identity.json'
    identity = dict(registration_sha256=sha(registration_path), source_binding=reg['source_binding'],
        runtime_paths=reg['runtime_paths'], class_names=runtime.names, actual_model_config=runtime.actual,
        numeric_policy=runtime.numeric, AWM_frozen=True, ECD=False, inference_GT_read=False,
        arms=list(ARMS), variant_metadata={k: b.metadata for k,b in bundles.items()},
        class_of_prompt=runtime.model.class_of_prompt.tolist(), checkpoint_io=load_diagnostic,
        device=runtime.torch.cuda.get_device_name(0))
    if identity_path.exists():
        if read(identity_path) != identity:
            raise ValueError('RESUME_IDENTITY_CHANGED')
    else:
        write(identity_path, identity)
    for index, row in enumerate(rows):
        receipt_path = folder / (row['task_id']+'.json')
        packed = receipt_path.with_suffix('.npz')
        if receipt_path.exists():
            receipt = read(receipt_path)
            if receipt['row'] != row or receipt['identity_sha256'] != sha(identity_path) or receipt['prediction_file_sha256'] != sha(packed):
                raise ValueError('INVALID_RESUME_RECEIPT')
            print('SKIP_VERIFIED', row['task_id'], flush=True)
            continue
        if packed.exists():
            raise ValueError('ORPHAN_PREDICTION_PRESERVED_MANUAL_REVIEW_REQUIRED')
        if sha(row['rgb_path']) != row['image_sha256']:
            raise ValueError('RGB_CHANGED')
        rgb = runtime.model.load_image(row['rgb_path']).convert('RGB')
        if [rgb.height, rgb.width] != row['image_hw']:
            raise ValueError('RGB_DIMENSIONS_CHANGED')
        predictions, traces, controls = {}, {}, {}
        order = list(ARMS) if index % 2 == 0 else list(reversed(ARMS))
        original_arrays = None
        for arm in order:
            out, detail, arr = observe(runtime, rgb, bundles.get(arm), cache,
                enabled=arm!='original', collect_arrays=(index==0 and arm=='original'))
            predictions.update({arm+'_'+k: v for k,v in out.items()})
            traces[arm] = detail
            if arm == 'original':
                original_arrays = arr
            print('ARM_COMPLETE', row['task_id'], arm, round(detail['seconds'],3), flush=True)
        if len({tuple(v['preview_active_classes']) for v in traces.values()}) != 1:
            raise ValueError('CPE_INTERVENTION_CHANGED_PREVIEW')
        if index == 0:
            out, detail, arrays = observe(runtime, rgb, None, cache, enabled=False, collect_arrays=True)
            for mode in ('anchor','awm'):
                error = np.abs(original_arrays[mode]-arrays[mode])
                mismatch = int(np.count_nonzero(predictions['original_'+mode] != out[mode]))
                controls[mode] = dict(max_abs=float(error.max()),mean_abs=float(error.mean()),
                    labels_different=mismatch, pixels=int(out[mode].size),
                    response_sha_equal=array_sha(original_arrays[mode])==array_sha(arrays[mode]))
                if error.max()>.02 or error.mean()>.0005 or mismatch>max(4,.001*out[mode].size):
                    write(folder/(row['task_id']+'.numerical_block.json'),controls)
                    raise ValueError('INDEPENDENT_FP16_REPEAT_EXCEEDS_FROZEN_DIAGNOSTIC_LIMIT')
            controls['repeat'] = detail
            del arrays, original_arrays, error
        temp = packed.with_name(packed.name+'.tmp.'+uuid.uuid4().hex)
        try:
            with temp.open('xb') as f:
                np.savez_compressed(f, **predictions)
                f.flush(); os.fsync(f.fileno())
            os.link(temp,packed)
        finally:
            if temp.exists():temp.unlink()
        write(receipt_path, dict(row=row,identity_sha256=sha(identity_path),prediction_file_sha256=sha(packed),
            prediction_sha256={k:array_sha(v) for k,v in predictions.items()},traces=traces,
            independent_repeat=controls,arm_order=order,model_init_seconds=runtime.init_seconds,
            context_construction_seconds=construction_seconds,GT_USED_IN_INFERENCE=False))
        print('PAIRED_CPE_SEALED', row['task_id'], flush=True)

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=('prepare','infer'))
    p.add_argument('--dataset',choices=DATASETS)
    a=p.parse_args()
    if a.command=='prepare':prepare()
    elif a.dataset:infer(a.dataset)
    else:p.error('infer requires --dataset')
