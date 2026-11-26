"""Local feature-affinity context on a fixed 8-connected grid."""
from __future__ import annotations

from typing import Iterator, Tuple

import torch
import torch.nn.functional as F


OFFSETS: Tuple[Tuple[int, int], ...] = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1), (0, 1),
    (1, -1), (1, 0), (1, 1),
)


def shifted_valid(value: torch.Tensor, dy: int, dx: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return neighbor values and a mask excluding image-border padding."""
    height, width = value.shape[-2:]
    shifted = torch.zeros_like(value)
    valid = torch.zeros((height, width), dtype=torch.bool, device=value.device)
    y_dst = slice(max(0, -dy), min(height, height - dy))
    x_dst = slice(max(0, -dx), min(width, width - dx))
    y_src = slice(max(0, dy), min(height, height + dy))
    x_src = slice(max(0, dx), min(width, width + dx))
    shifted[..., y_dst, x_dst] = value[..., y_src, x_src]
    valid[y_dst, x_dst] = True
    return shifted, valid


def iter_affinities(features: torch.Tensor) -> Iterator[tuple[int, int, torch.Tensor, torch.Tensor]]:
    """Yield positive cosine affinity and valid mask for every neighbor direction."""
    if features.ndim == 4:
        if features.shape[0] != 1:
            raise ValueError("features must have batch size one")
        features = features[0]
    if features.ndim != 3:
        raise ValueError("features must have shape [1,D,H,W] or [D,H,W]")
    normalized = F.normalize(features.float(), dim=0)
    for dy, dx in OFFSETS:
        neighbor, valid = shifted_valid(normalized, dy, dx)
        affinity = (normalized * neighbor).sum(0).clamp_min_(0)
        affinity.masked_fill_(~valid, 0)
        yield dy, dx, affinity, valid


def feature_affinity_context(
    scores: torch.Tensor,
    features: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute affinity-weighted 8-neighbor class support on the feature grid."""
    if scores.ndim != 3:
        raise ValueError("scores must have shape [C,H,W]")
    grid = features.shape[-2:]
    grid_scores = F.interpolate(
        scores[None].float(), size=grid, mode="bilinear", align_corners=False
    )[0]
    numerator = torch.zeros_like(grid_scores)
    denominator = torch.zeros(grid, dtype=torch.float32, device=scores.device)
    for dy, dx, affinity, _ in iter_affinities(features.to(scores.device)):
        neighbor, _ = shifted_valid(grid_scores, dy, dx)
        numerator.add_(neighbor * affinity.unsqueeze(0))
        denominator.add_(affinity)
    return numerator / denominator.clamp_min(eps).unsqueeze(0)


def affinity_separation(
    features: torch.Tensor,
    labels: torch.Tensor,
    boundary: torch.Tensor,
    ignore_index: int = 255,
) -> dict[str, float | int]:
    """GT-only diagnostic of same/different-label neighbor affinity."""
    grid = features.shape[-2:]
    labels_grid = F.interpolate(labels[None, None].float(), size=grid, mode="nearest")[0, 0].long()
    boundary_grid = F.interpolate(boundary[None, None].float(), size=grid, mode="nearest")[0, 0].bool()
    same_sum = different_sum = 0.0
    same_count = different_count = 0
    for dy, dx, affinity, valid in iter_affinities(features):
        neighbor_labels, _ = shifted_valid(labels_grid, dy, dx)
        mask = valid & boundary_grid & (labels_grid != ignore_index) & (neighbor_labels != ignore_index)
        same = mask & (labels_grid == neighbor_labels)
        different = mask & (labels_grid != neighbor_labels)
        same_sum += float(affinity[same].sum())
        different_sum += float(affinity[different].sum())
        same_count += int(same.sum())
        different_count += int(different.sum())
    return dict(same_sum=same_sum, same_count=same_count,
                different_sum=different_sum, different_count=different_count)
