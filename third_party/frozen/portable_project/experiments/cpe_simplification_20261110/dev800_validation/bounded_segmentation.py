"""Bound segmentation-head prompt samples while keeping upstream buckets intact.

Calls the original frozen head at a smaller batch shape. Floating-point kernel
selection can change; full-model GPU numerical equivalence is not established here.
"""
from contextlib import contextmanager
from hashlib import sha256
import inspect
from pathlib import Path
from types import MethodType

import torch


FROZEN_SOURCE = (Path(__file__).resolve().parents[3] /
                 "server_experiments/activesam_v2_abcd/vendor/activesam_v2/sam3/model/maskformer_segmentation.py")


def _is_frozen_head(head):
    try:
        return (type(head).__name__ == "UniversalSegmentationHead" and
                Path(inspect.getfile(type(head))).resolve() == FROZEN_SOURCE.resolve())
    except (TypeError, OSError):
        return False


def _guard_head(head):
    if not _is_frozen_head(head):
        raise TypeError("requires the frozen UniversalSegmentationHead")
    if any(module.training for module in head.modules()) or head.aux_masks:
        raise ValueError("requires eval mode throughout the head and aux_masks=False")
    if not head.use_encoder_inputs or head.no_dec:
        raise ValueError("requires use_encoder_inputs=True and no_dec=False")


@contextmanager
def scoped_bounded_segmentation(model, prompt_chunk=4):
    """Patch only model.sam3.segmentation_head.forward and yield JSON-safe counters."""
    if isinstance(prompt_chunk, bool) or not isinstance(prompt_chunk, int) or prompt_chunk < 1:
        raise ValueError("prompt_chunk must be a positive integer")
    head = model.sam3.segmentation_head
    _guard_head(head)
    original = head.forward
    had_own_method = "forward" in vars(head)
    own_method = vars(head).get("forward")
    counter = dict(prompt_chunk=prompt_chunk, calls=0, chunks=0, total_prompt_samples=0,
                   max_input_prompt_samples=0, max_chunk_prompt_samples=0,
                   encoder_decoder_bucket_unchanged=True,
                   full_model_gpu_equivalence_tested=False,
                   original_source_path=str(FROZEN_SOURCE),
                   original_source_sha256=sha256(FROZEN_SOURCE.read_bytes()).hexdigest(),
                   adapter_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())

    def bounded(self, backbone_feats, obj_queries, image_ids,
                encoder_hidden_states=None, prompt=None, prompt_mask=None, **kwargs):
        _guard_head(self)
        if not isinstance(encoder_hidden_states, torch.Tensor) or encoder_hidden_states.ndim != 3:
            raise ValueError("encoder_hidden_states must be [tokens, prompts, channels]")
        batch = encoder_hidden_states.shape[1]
        if batch < 1 or obj_queries.ndim != 4 or obj_queries.shape[1] != batch:
            raise ValueError("obj_queries must be [layers, prompts, queries, channels] with nonempty prompts")
        if not backbone_feats or any(feat.ndim != 4 or feat.shape[0] != 1 for feat in backbone_feats):
            raise ValueError("only one shared backbone image is supported")
        if image_ids.ndim != 1 or image_ids.numel() != batch or bool((image_ids != 0).any()):
            raise ValueError("image_ids must contain one zero per prompt")
        if prompt is not None and (prompt.ndim != 3 or prompt.shape[1] != batch):
            raise ValueError("prompt must be [tokens, prompts, channels]")
        if prompt_mask is not None and (prompt_mask.ndim != 2 or prompt_mask.shape[0] != batch):
            raise ValueError("prompt_mask must be [prompts, tokens]")
        counter["calls"] += 1
        counter["total_prompt_samples"] += batch
        counter["max_input_prompt_samples"] = max(counter["max_input_prompt_samples"], batch)
        outputs = []
        for start in range(0, batch, prompt_chunk):
            stop = min(start + prompt_chunk, batch)
            output = original(backbone_feats=backbone_feats, obj_queries=obj_queries[:, start:stop],
                              image_ids=image_ids[start:stop],
                              encoder_hidden_states=encoder_hidden_states[:, start:stop],
                              prompt=None if prompt is None else prompt[:, start:stop],
                              prompt_mask=None if prompt_mask is None else prompt_mask[start:stop], **kwargs)
            if (not isinstance(output, dict) or not {"pred_masks", "semantic_seg"} <= output.keys()
                    or output.keys() - {"pred_masks", "semantic_seg", "presence_logit"}):
                raise ValueError("unexpected segmentation-head output keys")
            for key, value in output.items():
                if value is None and key == "presence_logit":
                    continue
                if not isinstance(value, torch.Tensor) or value.ndim < 1 or value.shape[0] != stop - start:
                    raise ValueError(f"{key} must have the prompt sample dimension first")
            outputs.append(output)
            counter["chunks"] += 1
            counter["max_chunk_prompt_samples"] = max(counter["max_chunk_prompt_samples"], stop - start)
        if any(output.keys() != outputs[0].keys() for output in outputs):
            raise ValueError("inconsistent segmentation-head output keys across chunks")
        result = {}
        for key in outputs[0]:
            values = [output[key] for output in outputs]
            if any(value is None for value in values):
                if not all(value is None for value in values):
                    raise ValueError("inconsistent optional presence_logit across chunks")
                result[key] = None
            else:
                result[key] = torch.cat(values, dim=0)
        return result

    head.forward = MethodType(bounded, head)
    try:
        yield counter
    finally:
        if had_own_method:
            head.forward = own_method
        else:
            delattr(head, "forward")
