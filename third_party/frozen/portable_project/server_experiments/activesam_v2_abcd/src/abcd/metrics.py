from __future__ import annotations
import torch


def confusion_matrix(gt: torch.Tensor, pred: torch.Tensor, classes: int, ignore: int = 255) -> torch.Tensor:
    gt = gt.long().flatten().cpu(); pred = pred.long().flatten().cpu()
    valid = (gt != ignore) & (gt >= 0) & (gt < classes) & (pred >= 0) & (pred < classes)
    return torch.bincount(gt[valid] * classes + pred[valid], minlength=classes * classes).reshape(classes, classes)


def miou(matrix: torch.Tensor) -> float:
    matrix = matrix.double(); tp = matrix.diag(); union = matrix.sum(0) + matrix.sum(1) - tp
    return float((tp[union > 0] / union[union > 0]).mean() * 100.0)


def accuracy(matrix: torch.Tensor) -> float:
    return float(matrix.diag().sum() / matrix.sum().clamp_min(1) * 100.0)
