"""Scoped, query-only memory bound for the frozen ActiveSAM fuse_heads.

Every interpolation retains the full requested spatial size and float32 input.
Only the independent instance-query batch is split; no CPE/AWM state is touched.
"""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F


FROZEN_SOURCE = (Path(__file__).resolve().parents[3] /
                 "server_experiments/activesam_v2_abcd/vendor/activesam_v2/activesam/segmentor.py")


@contextmanager
def scoped_bounded_heads(model, query_chunk=8):
    """Temporarily replace only this model's fuse_heads; yield JSON-safe counters.

    With finite, non-NaN inputs, regrouping the maximum does not round values.
    Kernel-level bitwise equivalence must still be checked on the runtime used.
    Inference mode belongs to the caller, as it does for the frozen implementation.
    """
    if isinstance(query_chunk, bool) or not isinstance(query_chunk, int) or query_chunk < 1:
        raise ValueError("query_chunk must be a positive integer")
    counter = dict(query_chunk=query_chunk, calls=0, chunks=0,
                   total_confident_queries=0, max_confident_queries=0,
                   max_chunk_queries=0, original_source_path=str(FROZEN_SOURCE),
                   original_source_sha256=sha256(FROZEN_SOURCE.read_bytes()).hexdigest(),
                   adapter_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    had_own_method = "fuse_heads" in vars(model)
    own_method = vars(model).get("fuse_heads")

    def bounded(self, semantic_logits, mask_logits, scores, size):
        counter["calls"] += 1
        score_map = F.interpolate(semantic_logits[None, None].float(), size=size,
                                  mode="bilinear", align_corners=False)[0, 0].sigmoid()
        confident = scores > self.confidence_threshold
        indices = confident.nonzero(as_tuple=False).flatten()
        count = indices.numel()
        counter["total_confident_queries"] += count
        counter["max_confident_queries"] = max(counter["max_confident_queries"], count)
        for start in range(0, count, query_chunk):
            chunk = indices[start:start + query_chunk]
            counter["chunks"] += 1
            counter["max_chunk_queries"] = max(counter["max_chunk_queries"], chunk.numel())
            masks = F.interpolate(mask_logits[chunk][:, None].float(), size=size,
                                  mode="bilinear", align_corners=False)[:, 0].sigmoid()
            score_map = torch.maximum(score_map, (masks * scores[chunk][:, None, None]).amax(0))
            # Do not keep the previous upsampled query batch alive for the next interpolation.
            del masks
        return score_map

    model.fuse_heads = MethodType(bounded, model)
    try:
        yield counter
    finally:
        if had_own_method:
            model.fuse_heads = own_method
        else:
            delattr(model, "fuse_heads")
