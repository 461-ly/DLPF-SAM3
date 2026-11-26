from __future__ import annotations

from collections.abc import Sequence
import torch


def anchor_weighted_mean(anchor: torch.Tensor, auxiliaries: Sequence[torch.Tensor]) -> torch.Tensor:
    """Frozen Stage10 AWM: 2Q=0.5/0.25/0.25; 1Q=0.75/0.25; 0Q=A."""
    selected = list(auxiliaries[:2])
    result = anchor * (1.0 - 0.25 * len(selected))
    for auxiliary in selected:
        if auxiliary.shape != anchor.shape:
            raise ValueError("auxiliary and anchor maps must align")
        result = result + 0.25 * auxiliary.to(anchor)
    return result.clamp(0.0, 1.0)


def fuse_per_class(anchor: torch.Tensor, auxiliaries: dict[int, Sequence[torch.Tensor]], active) -> torch.Tensor:
    output = anchor.clone()
    for class_id in [int(x) for x in active]:
        output[class_id] = anchor_weighted_mean(anchor[class_id], auxiliaries.get(class_id, ()))
    return output
