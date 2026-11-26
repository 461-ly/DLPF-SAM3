"""GT-free cross-context corroboration. Per-view AWM remains unchanged.

Scores are already mapped to original RGB coordinates; crop needs no score
resize because the normal generator returns its crop's original pixel size.
No ECD, GT, class names, old predictions, or learned thresholds enter here.
"""
import numpy as np

METHODS = ('native', 'fixed_flip_mean', 'adaptive_crop_mean_control', 'cross_context_corroboration')


def labels(scores, background):
    s = np.asarray(scores)
    if s.ndim != 3 or not np.isfinite(s).all() or s.shape[0] < 1:
        raise ValueError('FINITE_C_H_W_SCORES_REQUIRED')
    y = s.argmax(0).astype(np.int64)
    if background is not None:
        if background != 0:
            raise ValueError('EXPLICIT_BACKGROUND_MUST_BE_ZERO')
        y[s.max(0) < .4] = background
    return y


def inverse_flip(scores):
    if np.asarray(scores).ndim != 3:
        raise ValueError('C_H_W_REQUIRED')
    return np.ascontiguousarray(scores[:, :, ::-1])


def select_crop(native, flipped, background):
    """One of four 3/4-side windows, maximal hard-label disagreement mass.

    Fixed coverage avoids tiny error-specific boxes and provides interior
    re-observation. Skip crop entirely if full-view labels agree everywhere.
    Top-left, top-right, bottom-left, bottom-right is the deterministic tie order.
    """
    if native.shape != flipped.shape:
        raise ValueError('VIEW_SPATIAL_OR_CLASS_MISMATCH')
    y0, yf = labels(native, background), labels(flipped, background)
    disagree = y0 != yf
    if not disagree.any():
        return None, {'disagreement_pixels': 0, 'window_disagreements': []}
    h, w = y0.shape
    ch, cw = max(1, (3 * h + 3) // 4), max(1, (3 * w + 3) // 4)
    boxes = [(x, y, x+cw, y+ch) for y in (0, h-ch) for x in (0, w-cw)]
    mass = [int(disagree[y0_:y1, x0:x1].sum()) for x0, y0_, x1, y1 in boxes]
    box = boxes[int(np.argmax(mass))]
    return box, {'disagreement_pixels': int(disagree.sum()), 'window_disagreements': mass}


def predict_all(native, flipped, crop, bbox, background, *, enabled=True):
    if native.shape != flipped.shape:
        raise ValueError('VIEW_SPATIAL_OR_CLASS_MISMATCH')
    y0, yf = labels(native, background), labels(flipped, background)
    if not enabled:
        return {name: y0.copy() for name in METHODS}, {'accepted_pixels': 0}
    mean = (native + flipped) * np.float32(.5)
    fixed = labels(mean, background)
    crop_mean, adaptive = fixed.copy(), y0.copy()
    accepted = 0
    if bbox is not None:
        x0, t, x1, b = map(int, bbox)
        h, w = y0.shape
        if not (0 <= x0 < x1 <= w and 0 <= t < b <= h):
            raise ValueError('CROP_BOUNDS_INVALID')
        if crop is None or crop.shape != (native.shape[0], b-t, x1-x0):
            raise ValueError('CROP_NATIVE_COORDINATE_SHAPE_MISMATCH')
        yc = labels(crop, background)
        crop_mean[t:b, x0:x1] = labels(
            (native[:, t:b, x0:x1] + flipped[:, t:b, x0:x1] + crop) / np.float32(3), background)
        original, mirror = y0[t:b, x0:x1], yf[t:b, x0:x1]
        # Do not make this an EPG/active-set recall module: a new view may not
        # introduce a class wholly unsupported in the original AWM response.
        supported = native.reshape(native.shape[0], -1).max(1) > 0
        if background is not None:
            supported[background] = True  # native explicit BG decision remains legal
        accept = (original != mirror) & (mirror == yc) & supported[yc]
        adaptive[t:b, x0:x1][accept] = yc[accept]
        accepted = int(accept.sum())
    elif crop is not None:
        raise ValueError('CROP_WITHOUT_BOUNDS')
    if np.any(adaptive[y0 == yf] != y0[y0 == yf]):
        raise AssertionError('STABLE_FULL_VIEW_PIXEL_OVERWRITTEN')
    return dict(zip(METHODS, (y0, fixed, crop_mean, adaptive))), {
        'accepted_pixels': accepted, 'stable_full_view_pixels': int((y0 == yf).sum()),
        'protected_changes': 0}
