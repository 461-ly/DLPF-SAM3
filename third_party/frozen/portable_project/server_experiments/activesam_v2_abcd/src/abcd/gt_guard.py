from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import builtins

FORBIDDEN = ("annotation", "annotations", "seg_map", "segmentation", "mask", "ground_truth")


@contextmanager
def forbid_calibration_gt_access():
    original = builtins.open
    def guarded(file, *args, **kwargs):
        text = str(Path(file)).replace("\\", "/").casefold()
        if any(token in text for token in FORBIDDEN):
            raise RuntimeError(f"calibration GT/annotation access is forbidden: {file}")
        return original(file, *args, **kwargs)
    builtins.open = guarded
    try:
        yield
    finally:
        builtins.open = original
