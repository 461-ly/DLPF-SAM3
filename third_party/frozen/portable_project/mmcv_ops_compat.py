"""Import shim for inference-only environments that ship ``mmcv-lite``.

ActiveSAM does not call MMCV's compiled operators, but importing MMSegmentation
eagerly imports training losses that reference them. Installing this shim
before importing MMSegmentation keeps those unused symbols importable while
failing loudly if an unavailable operator is ever executed.
"""
from __future__ import annotations

import sys
import types

import torch
import torch.nn.functional as F


def install() -> None:
    """Register an inference-safe ``mmcv.ops`` placeholder when needed."""
    try:
        import mmcv._ext  # type: ignore[import-not-found]  # noqa: F401
        return
    except (ImportError, ModuleNotFoundError):
        pass

    if "mmcv.ops" in sys.modules:
        return

    ops = types.ModuleType("mmcv.ops")
    ops.__file__ = __file__
    ops.__package__ = "mmcv"
    ops.__path__ = []
    ops.__all__ = []

    def unavailable(*args, **kwargs):
        raise RuntimeError(
            "mmcv.ops compiled extensions are unavailable. ActiveSAM can run "
            "inference without them, but the requested operator cannot execute."
        )

    class UnavailableOp(torch.nn.Module):
        def forward(self, *args, **kwargs):
            return unavailable(*args, **kwargs)

    def point_sample(input, points, align_corners=False, **kwargs):
        if points.dim() == 3:
            grid = points.unsqueeze(2) * 2 - 1
            return F.grid_sample(
                input, grid, align_corners=align_corners
            ).squeeze(-1)
        return unavailable(input, points, align_corners=align_corners, **kwargs)

    ops.point_sample = point_sample
    ops.sigmoid_focal_loss = unavailable

    def __getattr__(name):
        if name.startswith("__"):
            raise AttributeError(name)
        return UnavailableOp if name and name[0].isupper() else unavailable

    ops.__getattr__ = __getattr__
    sys.modules["mmcv.ops"] = ops
