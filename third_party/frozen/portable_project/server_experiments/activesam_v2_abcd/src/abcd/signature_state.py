from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass
class EstimatorState:
    sums: dict[str, torch.Tensor]
    sizes: dict[str, torch.Tensor]
    num_images: int


def dump_estimator(estimator) -> dict:
    return {"sums": {k: v.detach().cpu() for k, v in estimator.sums.items()},
            "sizes": {k: v.detach().cpu() for k, v in estimator.sizes.items()},
            "num_images": int(estimator.num_images),
            "num_classes": int(estimator.num_classes),
            "core_high": float(estimator.core_high), "core_low": float(estimator.core_low),
            "min_pixels": int(estimator.min_pixels)}


def restore_estimator(estimator, state: dict) -> None:
    if int(state["num_classes"]) != int(estimator.num_classes):
        raise RuntimeError("signature checkpoint class count mismatch")
    for group in estimator.GROUPS:
        estimator.sums[group].copy_(state["sums"][group].to(estimator.sums[group]))
        estimator.sizes[group].copy_(state["sizes"][group].to(estimator.sizes[group]))
    estimator.num_images = int(state["num_images"])
