"""Conservative smoke qualification for independent FP16 forwards only."""

import json

import numpy as np


LIMITS = {
    "max_abs_error": 0.02,
    "mean_abs_error": 0.0005,
    "label_mismatch_fraction": 0.001,
    "label_mismatch_pixel_floor": 4,
}


def compare_independent_scores(reference, observed, reference_labels, observed_labels, *, context):
    """Diagnose independent reruns without changing any score or label array.

    The bound is an engineering qualification, defined on the model's
    unnormalized [0,1] outputs. Callers must separately check the protocol
    and active class identities, and keep same-forward checks exact.
    """
    left, right = np.asarray(reference), np.asarray(observed)
    left_y, right_y = np.asarray(reference_labels), np.asarray(observed_labels)
    if (left.dtype != np.float32 or right.dtype != np.float32 or left.shape != right.shape
            or left.ndim != 3 or not left.size or left_y.shape != left.shape[1:] or right_y.shape != left_y.shape
            or left_y.dtype.kind not in "iu" or right_y.dtype.kind not in "iu"
            or int(min(left_y.min(), right_y.min())) < 0
            or int(max(left_y.max(), right_y.max())) >= left.shape[0]):
        raise ValueError("FP16_DIAGNOSTIC_OUTPUT_IDENTITY_INVALID")
    maximum, total = 0.0, 0.0
    # Chunk spatial rows as well as classes to bound temporary CPU memory.
    for a, b in zip(left, right, strict=True):
        for start in range(0, a.shape[0], 128):
            x, y = a[start:start + 128], b[start:start + 128]
            if (not np.isfinite(x).all() or not np.isfinite(y).all()
                    or min(x.min(), y.min()) < 0 or max(x.max(), y.max()) > 1):
                raise ValueError("FP16_DIAGNOSTIC_SCORE_OUTSIDE_FINITE_0_1")
            absolute = np.abs(x - y)
            maximum = max(maximum, float(absolute.max()))
            total += float(absolute.sum(dtype=np.float64))
    mean = total / left.size
    pixels = int(left_y.size)
    mismatch = int(np.count_nonzero(left_y != right_y))
    budget = max(LIMITS["label_mismatch_pixel_floor"], int(pixels * LIMITS["label_mismatch_fraction"]))
    passed = maximum <= LIMITS["max_abs_error"] and mean <= LIMITS["mean_abs_error"] and mismatch <= budget
    return dict(status="PASS" if passed else "FAIL", context=context, score_elements=int(left.size),
                max_abs_error=maximum, mean_abs_error=mean, label_pixels=pixels,
                label_mismatch_pixels=mismatch, label_mismatch_fraction=mismatch / pixels,
                label_mismatch_pixel_budget=budget, limits=dict(LIMITS))


def require_comparable(diagnostic):
    if diagnostic["status"] != "PASS":
        raise RuntimeError("FP16_NUMERICAL_DRIFT_LIMIT_EXCEEDED " + json.dumps(diagnostic, ensure_ascii=False))
