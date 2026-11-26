"""Score-tensor adapter for the byte-identical frozen Stage37 FASC-v1 math."""
from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F

from adapters.frozen_stage37.fasc import boundary_mask, candidate_mask
from adapters.frozen_stage37.feature_affinity import feature_affinity_context


@dataclass
class FASCScoreTensorResult:
    scores: torch.Tensor
    prediction: torch.Tensor
    boundary: torch.Tensor
    eligible: torch.Tensor
    candidates: torch.Tensor
    context_scores: torch.Tensor


def fasc_v1_score_tensor(scores: torch.Tensor, features: torch.Tensor,
                         excluded_class: int | None = None, eps: float = 1e-6) -> FASCScoreTensorResult:
    """Expose frozen FASC candidate agreement as a complete continuous tensor.

    At eligible one-pixel boundaries, candidate entries are the exact frozen
    G_c and non-candidates are zero. Elsewhere, scores are unchanged. Therefore
    argmax is exactly the frozen Stage37 pre-MABC winner without inventing any
    threshold, bonus, softmax, or hard-label injection.
    """
    if features.ndim == 4 and features.shape[0] == 1:
        features = features[0]
    if scores.ndim != 3 or features.ndim != 3:
        raise ValueError("scores/features must be [C,H,W] and [D,h,w] (optional feature batch size 1)")
    raw = scores.argmax(0)
    boundary = boundary_mask(raw)
    candidates = candidate_mask(scores, raw)
    if excluded_class is not None:
        if not 0 <= int(excluded_class) < scores.shape[0]:
            raise ValueError("excluded_class is outside class dimension")
        candidates[int(excluded_class)] = False
    context_grid = feature_affinity_context(scores, features, eps)
    context = F.interpolate(context_grid[None], size=scores.shape[-2:], mode="bilinear", align_corners=False)[0]
    agreement = torch.sqrt(scores.float().clamp_min(0).add(eps) * context.clamp_min(0).add(eps))
    agreement.masked_fill_(~candidates, 0.0)
    eligible = boundary.clone()
    if excluded_class is not None:
        eligible &= raw != int(excluded_class)
    output = torch.where(eligible.unsqueeze(0), agreement, scores.float())
    prediction = output.argmax(0)
    return FASCScoreTensorResult(output.clamp(0, 1), prediction, boundary, eligible, candidates, context)
