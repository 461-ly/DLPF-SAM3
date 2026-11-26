"""Only crop position changes; frozen multiview fusion is loaded byte-for-byte.

No GT, image index, class names, or dataset-specific rule enters selection.
All crop strategies share the original no-disagreement skip condition.
"""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / 'deps' / 'multiview_original'
RANDOM_SEED = 20260917
STRATEGIES = ('fixed', 'random', 'adaptive')
METHODS = ('native', 'fixed_flip_mean', 'fixed_crop_mean', 'random_crop_mean',
           'adaptive_crop_mean_control', 'cross_context_corroboration')


def load_original_method():
    path = ORIGINAL / 'method.py'
    spec = importlib.util.spec_from_file_location('_crop_ablation_frozen_method', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def corner_windows(height, width):
    if height < 1 or width < 1:
        raise ValueError('POSITIVE_IMAGE_DIMENSIONS_REQUIRED')
    ch, cw = max(1, (3 * height + 3) // 4), max(1, (3 * width + 3) // 4)
    return [(x, y, x + cw, y + ch)
            for y in (0, height - ch) for x in (0, width - cw)]


def image_random_corner(image_sha256):
    """SHA256(seed + RGB SHA), first eight bytes big endian, modulo four.

    This is independent of manifest order, process scheduling, and GT.
    The seed is fixed before any ablation performance is inspected.
    """
    image_sha256 = str(image_sha256).lower()
    if len(image_sha256) != 64 or any(c not in '0123456789abcdef' for c in image_sha256):
        raise ValueError('RGB_SHA256_REQUIRED')
    payload = f'crop-selection-ablation:{RANDOM_SEED}:{image_sha256}'.encode('ascii')
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big') % 4


def select_positions(native, flipped, background, image_sha256, *, original=None):
    old = original or load_original_method()
    adaptive_box, selection = old.select_crop(native, flipped, background)
    boxes = corner_windows(native.shape[1], native.shape[2])
    random_index = image_random_corner(image_sha256)
    if adaptive_box is None:
        chosen = {name: None for name in STRATEGIES}
        adaptive_index = None
    else:
        adaptive_index = boxes.index(tuple(adaptive_box))
        chosen = dict(fixed=boxes[0], random=boxes[random_index], adaptive=tuple(adaptive_box))
    return chosen, dict(
        selection_rule_version='CROP_POSITION_ONLY_V1',
        random_seed=RANDOM_SEED,
        random_rule='SHA256(crop-selection-ablation:20260917:lowercase_RGB_SHA256) first8bytes big-endian mod4',
        corner_order=['top_left', 'top_right', 'bottom_left', 'bottom_right'],
        candidate_boxes=[list(b) for b in boxes], fixed_corner_index=0,
        random_corner_index=random_index, adaptive_corner_index=adaptive_index,
        common_no_disagreement_skip=adaptive_box is None,
        logical_view_count={name: 2 if chosen[name] is None else 3 for name in STRATEGIES},
        **selection)


def predict_from_views(native, flipped, crops, positions, background, *, enabled=True, original=None):
    """Use the exact old arithmetic, separately for each selected crop.

    crops maps bounding-box tuples to normal frozen AWM responses in crop pixel
    coordinates. Unique boxes are evaluated once by the worker, never averaged
    together. Corrected labels are not used to choose another view.
    """
    old = original or load_original_method()
    if set(positions) != set(STRATEGIES):
        raise ValueError('THREE_CROP_STRATEGIES_REQUIRED')
    required = {tuple(box) for box in positions.values() if box is not None}
    if set(crops) != required:
        raise ValueError('UNIQUE_CROP_RESPONSE_SET_MISMATCH')
    native_before = hashlib.sha256(np.asarray(native).tobytes()).hexdigest()
    flipped_before = hashlib.sha256(np.asarray(flipped).tobytes()).hexdigest()
    crop_before = {box: hashlib.sha256(np.asarray(scores).tobytes()).hexdigest()
                   for box, scores in crops.items()}
    results, details = {}, {}
    for name in STRATEGIES:
        box = positions[name]
        crop = None if box is None else crops[tuple(box)]
        pred, detail = old.predict_all(native, flipped, crop, box, background, enabled=enabled)
        if not results:
            results['native'] = pred['native']
            results['fixed_flip_mean'] = pred['fixed_flip_mean']
        elif (not np.array_equal(results['native'], pred['native']) or
              not np.array_equal(results['fixed_flip_mean'], pred['fixed_flip_mean'])):
            raise AssertionError('SHARED_NATIVE_OR_FLIP_CHANGED')
        result_name = dict(fixed='fixed_crop_mean', random='random_crop_mean',
                           adaptive='adaptive_crop_mean_control')[name]
        results[result_name] = pred['adaptive_crop_mean_control']
        details[name] = detail
        if name == 'adaptive':
            results['cross_context_corroboration'] = pred['cross_context_corroboration']
    if (native_before != hashlib.sha256(np.asarray(native).tobytes()).hexdigest() or
            flipped_before != hashlib.sha256(np.asarray(flipped).tobytes()).hexdigest() or
            any(crop_before[box] != hashlib.sha256(np.asarray(scores).tobytes()).hexdigest()
                for box, scores in crops.items())):
        raise AssertionError('INPUT_RESPONSE_MUTATED')
    return {name: results[name] for name in METHODS}, details
