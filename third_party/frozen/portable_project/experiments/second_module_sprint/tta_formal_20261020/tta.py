"""Frozen Random Crop TTA and separately configured coverage-normalized sliding.

This module receives full-class float32 continuous AWM responses, already at
each RGB view's original pixel resolution. It never resizes, infers class
channel identity, reads GT, performs model inference, or changes AWM/EPG.
Storage float32 does not imply a particular model inference precision.
"""
from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

RANDOM_SEED = 20260917
RANDOM_RULE = "SHA256(crop-selection-ablation:20260917:lowercase_RGB_SHA256) first8bytes big-endian mod4"
CORNER_ORDER = ("top_left", "top_right", "bottom_left", "bottom_right")


def validate_scores(scores, *, shape=None):
    """Fail on anomalous responses; do not silently clip/cast/resize them."""
    s = np.asarray(scores)
    if s.ndim != 3 or min(s.shape) < 1 or s.dtype != np.float32:
        raise ValueError("FLOAT32_POSITIVE_C_H_W_SCORES_REQUIRED")
    if shape is not None and s.shape != tuple(shape):
        raise ValueError("VIEW_SPATIAL_OR_CLASS_MISMATCH")
    if not np.isfinite(s).all():
        raise ValueError("NONFINITE_AWM_RESPONSE")
    if s.min() < 0 or s.max() > 1:
        raise ValueError("AWM_RESPONSE_OUTSIDE_0_1")
    return s


def labels(scores, background):
    """Exact frozen argmax then max<0.4 explicit BG0 decision."""
    s = validate_scores(scores)
    y = s.argmax(0).astype(np.int64)
    if background is not None:
        if background != 0:
            raise ValueError("EXPLICIT_BACKGROUND_MUST_BE_ZERO")
        y[s.max(0) < .4] = background
    return y


def inverse_flip(scores):
    s = validate_scores(scores)
    return np.ascontiguousarray(s[:, :, ::-1])


def corner_windows(height, width):
    """Historical four-corner order, including duplicates for tiny images."""
    if (not isinstance(height, (int, np.integer)) or
            not isinstance(width, (int, np.integer)) or min(height, width) < 1):
        raise ValueError("POSITIVE_INTEGER_IMAGE_DIMENSIONS_REQUIRED")
    ch, cw = max(1, (3 * height + 3) // 4), max(1, (3 * width + 3) // 4)
    return [(x, y, x + cw, y + ch)
            for y in (0, height - ch) for x in (0, width - cw)]


def image_random_corner(image_sha256):
    image_sha256 = str(image_sha256).lower()
    if len(image_sha256) != 64 or any(c not in "0123456789abcdef" for c in image_sha256):
        raise ValueError("RGB_SHA256_REQUIRED")
    payload = f"crop-selection-ablation:{RANDOM_SEED}:{image_sha256}".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % 4


def select_random_crop(native, flipped, background, image_sha256):
    """Select by RGB SHA only; skip exactly when frozen BG labels agree."""
    native = validate_scores(native)
    flipped = validate_scores(flipped, shape=native.shape)
    y0, yf = labels(native, background), labels(flipped, background)
    disagree = y0 != yf
    boxes = corner_windows(*native.shape[1:])
    random_index = image_random_corner(image_sha256)
    skip = not disagree.any()
    box = None if skip else boxes[random_index]
    # The historical selector also computed all four masses for its adaptive
    # comparison. Record them for exact reproducibility, not for random choice.
    masses = ([] if skip else
              [int(disagree[t:b, l:r].sum()) for l, t, r, b in boxes])
    return box, {
        "random_seed": RANDOM_SEED,
        "random_rule": RANDOM_RULE,
        "corner_order": list(CORNER_ORDER),
        "candidate_boxes": [list(b) for b in boxes],
        "random_corner_index": random_index,
        "common_no_disagreement_skip": bool(skip),
        "disagreement_pixels": int(disagree.sum()),
        "window_disagreements": masses,
        "logical_view_count": 2 if skip else 3,
    }


def _box(box, height, width):
    if box is None or len(box) != 4:
        raise ValueError("CROP_BOUNDS_INVALID")
    if any(not isinstance(v, (int, np.integer)) for v in box):
        raise ValueError("INTEGER_CROP_BOUNDS_REQUIRED")
    l, t, r, b = map(int, box)
    if not (0 <= l < r <= width and 0 <= t < b <= height):
        raise ValueError("CROP_BOUNDS_INVALID")
    return l, t, r, b


def fuse_random_crop(native, flipped, crop, bbox, *, enabled=True):
    """Historical arithmetic order is deliberate, including its float32 ops.

    ROI: (S_native + S_flip + S_crop) / float32(3).
    Outside: (S_native + S_flip) * float32(.5).
    No labels are fused. When disabled, other view arguments may be None.
    """
    native = validate_scores(native)
    if not enabled:
        return native.copy()
    flipped = validate_scores(flipped, shape=native.shape)
    mean = (native + flipped) * np.float32(.5)
    if bbox is None:
        if crop is not None:
            raise ValueError("CROP_WITHOUT_BOUNDS")
    else:
        l, t, r, b = _box(bbox, *native.shape[1:])
        crop = validate_scores(crop, shape=(native.shape[0], b - t, r - l))
        mean[:, t:b, l:r] = (native[:, t:b, l:r] + flipped[:, t:b, l:r] + crop) / np.float32(3)
    return validate_scores(mean)


def predict_random_crop(native, flipped, crop, bbox, background, *, enabled=True):
    scores = fuse_random_crop(native, flipped, crop, bbox, enabled=enabled)
    return labels(scores, background), {
        "enabled": bool(enabled),
        "bbox": None if bbox is None or not enabled else list(bbox),
        "logical_view_count": 1 if not enabled else (2 if bbox is None else 3),
        "continuous_fusion": True,
        "score_dtype": str(scores.dtype),
    }


def sliding_windows(height, width):
    """Fixed 75%-side overlapping corner grid; deduplicate identical RGB ROIs.

    Original-RGB effective stride is (H-ceil(.75H), W-ceil(.75W)). This is
    distinct from FreeCP's absolute crop/stride on a pre-resized CLIP image.
    """
    return list(dict.fromkeys(corner_windows(height, width)))


class SlidingAccumulator:
    """Stream each independently inferred window once, with explicit channels.

    add order must equal expected_boxes to keep float32 summation deterministic.
    Pure sliding is finish(). A distinct global+sliding configuration calls
    finish(native=S_native), implementing .5*Native + .5*coverage-normalized-S.
    """

    def __init__(self, image_shape, num_classes, expected_boxes, channel_ids: Sequence):
        if len(image_shape) != 2:
            raise ValueError("H_W_IMAGE_SHAPE_REQUIRED")
        h, w = image_shape
        corner_windows(h, w)  # validates dimensions, without prescribing boxes
        if not isinstance(num_classes, (int, np.integer)) or num_classes < 1:
            raise ValueError("POSITIVE_NUM_CLASSES_REQUIRED")
        ids = tuple(channel_ids)
        if len(ids) != num_classes or len(set(ids)) != num_classes:
            raise ValueError("UNIQUE_FULL_CLASS_CHANNEL_IDS_REQUIRED")
        boxes = tuple(_box(b, h, w) for b in expected_boxes)
        if not boxes or len(set(boxes)) != len(boxes):
            raise ValueError("UNIQUE_EXPECTED_WINDOWS_REQUIRED")
        planned = np.zeros((h, w), dtype=np.uint32)
        for l, t, r, b in boxes:
            planned[t:b, l:r] += 1
        if (planned == 0).any():
            raise ValueError("PLANNED_WINDOWS_LEAVE_ZERO_COVERAGE")
        self.shape = (int(num_classes), int(h), int(w))
        self.channel_ids = ids
        self.expected_boxes = boxes
        self.planned_coverage = planned
        self.sum_scores = np.zeros(self.shape, dtype=np.float32)
        self.coverage = np.zeros((h, w), dtype=np.uint32)
        self.completed = 0
        self._sealed = False

    def add(self, bbox, scores, channel_ids):
        if self._sealed or self.completed == len(self.expected_boxes):
            raise ValueError("UNEXPECTED_EXTRA_WINDOW")
        bbox = _box(bbox, *self.shape[1:])
        if bbox != self.expected_boxes[self.completed]:
            raise ValueError("WINDOW_ORDER_OR_IDENTITY_MISMATCH")
        if tuple(channel_ids) != self.channel_ids:
            raise ValueError("CLASS_CHANNEL_IDENTITY_MISMATCH")
        l, t, r, b = bbox
        s = validate_scores(scores, shape=(self.shape[0], b - t, r - l))
        self.sum_scores[:, t:b, l:r] += s
        self.coverage[t:b, l:r] += 1
        self.completed += 1

    def finish(self, native=None):
        if (self.completed != len(self.expected_boxes) or
                not np.array_equal(self.coverage, self.planned_coverage) or
                (self.coverage == 0).any()):
            raise ValueError("INCOMPLETE_SLIDING_WINDOW_COVERAGE")
        mean = self.sum_scores / self.coverage.astype(np.float32)[None, :, :]
        if native is not None:
            native = validate_scores(native, shape=self.shape)
            mean = (native + mean) * np.float32(.5)
        self._sealed = True
        return validate_scores(mean), self.coverage.copy()
