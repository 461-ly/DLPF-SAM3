"""Feature-Affinity Spatial Competition (FASC)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .feature_affinity import OFFSETS, feature_affinity_context, shifted_valid
from .spatial_mean import spatial_mean_context


VARIANTS = (
    "spatial_mean_global",
    "spatial_mean_boundary",
    "fasc_global",
    "fasc_boundary",
)


@dataclass
class SpatialCompetitionResult:
    prediction: torch.Tensor
    boundary: torch.Tensor
    eligible: torch.Tensor
    context_winner: torch.Tensor
    context_scores: torch.Tensor


def boundary_mask(prediction: torch.Tensor) -> torch.Tensor:
    """Eight-connected hard-label boundary without padding artifacts."""
    boundary = torch.zeros_like(prediction, dtype=torch.bool)
    for dy, dx in OFFSETS:
        neighbor, valid = shifted_valid(prediction, dy, dx)
        boundary |= valid & (neighbor != prediction)
    return boundary


def candidate_mask(scores: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
    """Top-2 plus hard labels found in the direct neighborhood."""
    classes = scores.shape[0]
    candidates = torch.zeros_like(scores, dtype=torch.bool)
    top2 = scores.topk(k=min(2, classes), dim=0).indices
    candidates.scatter_(0, top2, torch.ones_like(top2, dtype=torch.bool))
    for dy, dx in OFFSETS:
        neighbor, valid = shifted_valid(prediction, dy, dx)
        local = torch.zeros_like(candidates)
        local.scatter_(0, neighbor.unsqueeze(0), valid.unsqueeze(0))
        candidates |= local
    return candidates


def compete(
    scores: torch.Tensor,
    features: torch.Tensor,
    variant: str,
    excluded_class: int | None = None,
    eps: float = 1e-6,
) -> SpatialCompetitionResult:
    """Apply parameter-free geometric local context competition.

    Context is computed at the existing SAM3 feature resolution and bilinearly
    mapped to the score grid. Only Stage-10 top-2 and neighboring hard labels
    may compete. The optional explicit background is never reconsidered.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown Stage13 variant: {variant}")
    if scores.ndim != 3:
        raise ValueError("scores must have shape [C,H,W]")
    raw = scores.argmax(0)
    boundary = boundary_mask(raw)
    use_affinity = variant.startswith("fasc_")
    context_grid = (feature_affinity_context(scores, features, eps) if use_affinity
                    else spatial_mean_context(scores, features.shape[-2:]))
    context = F.interpolate(
        context_grid[None], size=scores.shape[-2:], mode="bilinear", align_corners=False
    )[0]
    candidates = candidate_mask(scores, raw)
    if excluded_class is not None:
        if not 0 <= int(excluded_class) < scores.shape[0]:
            raise ValueError("excluded_class is outside the class dimension")
        candidates[int(excluded_class)] = False
    agreement = torch.sqrt(scores.float().clamp_min(0).add(eps) * context.clamp_min(0).add(eps))
    agreement.masked_fill_(~candidates, -torch.inf)
    winner = agreement.argmax(0)
    context_candidate = context.masked_fill(~candidates, -torch.inf).argmax(0)
    eligible = raw != int(excluded_class) if excluded_class is not None else torch.ones_like(raw, dtype=torch.bool)
    if variant.endswith("_boundary"):
        eligible &= boundary
    prediction = torch.where(eligible, winner, raw)
    return SpatialCompetitionResult(prediction, boundary, eligible, context_candidate, context)
