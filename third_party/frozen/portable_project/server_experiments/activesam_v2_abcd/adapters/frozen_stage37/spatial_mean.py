"""Unweighted spatial-mean control for Stage 13."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .feature_affinity import OFFSETS, shifted_valid


def spatial_mean_context(scores: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """Compute the valid-neighbor mean on the requested feature grid."""
    if scores.ndim != 3:
        raise ValueError("scores must have shape [C,H,W]")
    grid_scores = F.interpolate(
        scores[None].float(), size=grid, mode="bilinear", align_corners=False
    )[0]
    total = torch.zeros_like(grid_scores)
    count = torch.zeros(grid, dtype=torch.float32, device=scores.device)
    for dy, dx in OFFSETS:
        neighbor, valid = shifted_valid(grid_scores, dy, dx)
        total.add_(neighbor)
        count.add_(valid)
    return total / count.clamp_min(1).unsqueeze(0)
