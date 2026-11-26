"""One RGB, fresh frozen model, up to three sequential ordinary AWM calls.

Run only under the unchanged Turing wrapper. No GT path or evaluation manifest
is accepted by this entry point. Predictions are small; dense maps are not saved.
"""
import argparse
import gc
import hashlib
import importlib.util
import inspect
import os
from pathlib import Path
import random
import socket
import sys
import time
import traceback
import types

import numpy as np
from common import BACKGROUND, HERE, identity, load, publish, sha
from method import inverse_flip, labels, predict_all, select_crop


def blocked_network(*a, **k):
    raise RuntimeError('NETWORK_DISABLED_EXISTING_ASSETS_ONLY')


def numeric_policy(torch, wrapper, expected):
    policy = dict(autocast_cuda_enabled=bool(torch.is_autocast_enabled('cuda')),
                  autocast_cuda_dtype=str(torch.get_autocast_dtype('cuda')),
                  autocast_cache_enabled=bool(torch.is_autocast_cache_enabled()),
                  efficient_sdp=bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
                  flash_sdp=bool(torch.backends.cuda.flash_sdp_enabled()),
                  math_sdp=bool(torch.backends.cuda.math_sdp_enabled()),
                  cudnn_sdp=bool(torch.backends.cuda.cudnn_sdp_enabled()),
                  matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                  cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
                  fp16_reduced_precision_reduction=bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction))
    for name in policy:
        if policy[name] != expected[name]:
            raise RuntimeError(f'ACTUAL_NUMERIC_POLICY_DIFFERS: {name}: {policy[name]}')
    actual = getattr(getattr(torch.autocast, '__code__', None), 'co_filename', '')
    if (getattr(torch.autocast, '__name__', '') != 'turing_autocast'
            or Path(actual).resolve() != Path(wrapper).resolve()):
        raise RuntimeError('UNCHANGED_FP16_WRAPPER_NOT_ACTIVE')
    return policy


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('--job', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    job = load(a.job)
    if set(job) != {'row', 'paths', 'contract_sha256', 'method_sha256', 'code_sha256'}:
        raise ValueError('RGB_ONLY_JOB_SCHEMA_REQUIRED')
    p, row = job['paths'], job['row']
    forbidden = ('gt', 'label', 'seg_map', 'eval')
    if any(any(x in k.lower() for x in forbidden) for k in row):
        raise ValueError('GT_FIELD_IN_INFERENCE_JOB')
    if set(p) != {'bundle_root', 'checkpoint', 'wrapper', 'mmcv_compat', 'windows_image_import_guard'}:
        raise ValueError('RGB_ONLY_RUNTIME_PATHS_REQUIRED')
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    status = dict(complete=False, row=row, job_sha256=sha(a.job),
                  method_sha256=sha(HERE / 'method.py'), GT_USED_IN_INFERENCE=False,
                  ECD_USED=False, AWM_MODIFIED=False, original_scores_saved=False)
    try:
        contract = load(HERE / 'input_contract.json')
        if job['code_sha256'] != {n: sha(HERE / n) for n in ('common.py', 'method.py', 'worker.py')}:
            raise ValueError('INFERENCE_CODE_CHANGED_SINCE_JOB_CREATION')
        if sha(HERE / 'input_contract.json') != job['contract_sha256'] or status['method_sha256'] != job['method_sha256']:
            raise ValueError('JOB_SOURCE_BINDING_CHANGED')
        bundle = Path(p['bundle_root']).resolve(strict=True)
        for rel, expected in contract['files'].items():
            if sha(bundle / rel) != expected:
                raise ValueError(f'FROZEN_SOURCE_CHANGED: {rel}')
        for key, target in [('checkpoint', p['checkpoint']), ('wrapper', p['wrapper'])]:
            if sha(target) != contract[key + '_sha256']:
                raise ValueError(f'FROZEN_ASSET_CHANGED: {key}')
        if sha(row['rgb_path']) != row['image_sha256']:
            raise ValueError('RGB_IDENTITY_MISMATCH')
        socket.socket.connect = blocked_network
        socket.socket.connect_ex = blocked_network
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        import torch
        policy = numeric_policy(torch, p['wrapper'], contract['numeric_policy'])
        status['numeric_policy'] = dict(policy, torch=torch.__version__,
                                        device=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
        torch.manual_seed(71821)
        np.random.seed(71821)
        random.seed(71821)
        sys.path[:0] = [str(bundle / 'src'), str(bundle), str(bundle / 'vendor/activesam_v2')]
        if p['mmcv_compat']:
            spec = importlib.util.spec_from_file_location('_explicit_mmcv_import_compat', p['mmcv_compat'])
            compat = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(compat)
            compat.install()
            status['mmcv_import_compat_sha256'] = sha(p['mmcv_compat'])
        if p['windows_image_import_guard']:
            if sys.platform != 'win32':
                raise RuntimeError('WINDOWS_GUARD_NOT_ALLOWED_ON_SERVER')
            guard = types.ModuleType('sam3.model.edt')
            def unavailable(*args, **kwargs):
                raise RuntimeError('TRACKER_NOT_AUTHORIZED_IMAGE_ONLY')
            guard.edt_triton = unavailable
            sys.modules[guard.__name__] = guard
        from abcd import model_factory, v2_adapter, fusion
        from abcd.prompt_manifest import load_selected_prompts
        from activesam import segmentor, sam3_utils
        from sam3 import model_builder
        from sam3.model import model_misc, sam3_image, maskformer_segmentation, decoder
        modules = (model_factory, v2_adapter, fusion, segmentor, sam3_utils,
                   model_misc, sam3_image, maskformer_segmentation, decoder, model_builder)
        for module, relative in zip(modules, contract['files']):
            if Path(inspect.getsourcefile(module)).resolve() != (bundle / relative).resolve():
                raise RuntimeError(f'WRONG_IMPORT_ORIGIN: {module.__name__}')
        t = time.perf_counter()
        model, cfg, names = model_factory.build_model(bundle, row['dataset'], p['checkpoint'])
        torch.cuda.synchronize()
        status['model_initialization_seconds'] = time.perf_counter() - t
        ds_expected = contract['datasets'][row['dataset']]
        if names != ds_expected['class_names'] or sha(cfg.model.vocabulary) != ds_expected['vocabulary_sha256']:
            raise ValueError('CLASS_ORDER_OR_VOCABULARY_CHANGED')
        for relative, expected in ds_expected['files'].items():
            if sha(bundle / relative) != expected:
                raise ValueError(f'FROZEN_DATASET_CONFIG_OR_PROMPTS_CHANGED: {relative}')
        actual = dict(resolution=model.processor.resolution, preview_resolution=model.preview_processor.resolution,
                      preview_layers=model.preview_layers, preview_queries=model.preview_queries,
                      tau=model.tau, bucket_size=model.bucket_size, confidence_threshold=model.confidence_threshold,
                      neighbor_tokens=cfg.model.get('neighbor_tokens', 2), hypernym_tokens=cfg.model.get('hypernym_tokens', 2),
                      canonical_names=bool(model.text_encoder.canonical))
        for key, value in actual.items():
            if value != ds_expected['model_config'][key]:
                raise ValueError(f'FROZEN_MODEL_SETTING_CHANGED: {key}')
        bg = BACKGROUND.get(row['dataset'])
        if model.ecd is not None or model.training or any(x.requires_grad for x in model.parameters()) or model.background_label != bg:
            raise ValueError('FROZEN_EVAL_NO_ECD_BACKGROUND_REQUIRED')
        selected = load_selected_prompts(bundle / 'manifests/selected_prompts' / f"{row['dataset']}.json", names)
        generator = v2_adapter.V2ABCDScoreGenerator(model, selected, fasc_enabled=False, background_label=bg)
        rgb = model.load_image(row['rgb_path'])
        h, w = rgb.height, rgb.width
        views = []
        def generate(image, name):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            rows = generator(image, (image.height, image.width))
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            s = rows.awm.detach().cpu().numpy().copy()
            if s.shape != (len(names), image.height, image.width) or not np.isfinite(s).all():
                raise ValueError('AWM_VIEW_SHAPE_OR_VALUE_INVALID')
            views.append(dict(name=name, image_hw=[image.height, image.width], seconds=elapsed,
                              peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                              runtime=rows.runtime, active_ids=rows.active.detach().cpu().tolist(),
                              full_image_encoder_calls=1, preview_image_encoder_calls=1 if model.tau > 0 else 0))
            del rows
            return s
        from PIL import Image
        native = generate(rgb, 'original')
        native_sha = hashlib.sha256(native.tobytes()).hexdigest()
        y0 = labels(native, bg)
        mirror = inverse_flip(generate(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT), 'horizontal_flip'))
        box, selection = select_crop(native, mirror, bg)
        crop = generate(rgb.crop(box), 'adaptive_crop') if box is not None else None
        post = time.perf_counter()
        preds, detail = predict_all(native, mirror, crop, box, bg)
        disabled, _ = predict_all(native, mirror, crop, box, bg, enabled=False)
        if (any(not np.array_equal(y, y0) for y in disabled.values())
                or hashlib.sha256(native.tobytes()).hexdigest() != native_sha):
            raise AssertionError('DISABLED_OR_BASELINE_IMMUTABILITY_FAILURE')
        output = out / 'predictions.npz'
        with output.open('xb') as f:
            np.savez_compressed(f, **{k: y.astype(np.uint16) for k, y in preds.items()})
        status.update(complete=True, bbox=None if box is None else list(box), selection=selection,
                      detail=detail, views=views, postprocess_seconds=time.perf_counter()-post,
                      full_view_forward_count=len(views), extra_AWM_calls=len(views)-1,
                      disabled_mismatch=0, original_array_sha256=native_sha,
                      predictions_sha256=sha(output), class_names=names,
                      class_count=len(names), image_hw=[h, w],
                      source_contract_sha256=job['contract_sha256'], actual_model_config=actual)
        print(f"COMPLETE {row['dataset']} index={row['index']} views={len(views)}", flush=True)
    except BaseException as exc:
        status['failure'] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(),
                                 classification='LOCAL_OR_SERVER_PROTOCOL_BLOCKED_NOT_METHOD_FAILURE')
        raise
    finally:
        publish(out / 'run.json', status)


if __name__ == '__main__':
    main()
