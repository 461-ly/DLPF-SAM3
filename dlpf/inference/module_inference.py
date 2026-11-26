"""Inference for the five fixed ablation rows."""
from contextlib import ExitStack
import time

import numpy as np

from ablation_runtime import run_image
from bounded_heads import scoped_bounded_heads
from bounded_segmentation import scoped_bounded_segmentation
from k3_context import use_k3_replacement_context
from tta import labels


def raw_sam3(runtime, rgb):
    """Decode every frozen vocabulary prompt with the full SAM3 decoder.

    Use the benchmark's shared dense head/alias/background readout. Reduce
    aliases as their score maps arrive to avoid storing all full-size maps.
    """
    model, torch = runtime.model, runtime.torch
    original_cache = model.text_encoder.cache
    runtime.start_image()
    try:
        model.text_encoder.cache = dict(original_cache)
        size = rgb.height, rgb.width
        with torch.inference_mode(), torch.autocast(model.device.type, dtype=torch.bfloat16):
            state = model.processor.set_image(rgb)
            scores = torch.zeros((len(runtime.names), *size), device=model.device)
            ids = torch.arange(len(model.prompts), device=model.device)
            class_ids = model.class_of_prompt.tolist()
            buckets = 0
            for prompt_ids in ids.split(model.bucket_size):
                backbone, encoded, tokens, mask = model.encode(state, prompt_ids, with_context=False)
                out, hs = model.run_decoder(encoded, tokens, mask)
                model.sam3._run_segmentation_heads(
                    out=out, backbone_out=backbone, img_ids=torch.zeros_like(prompt_ids),
                    vis_feat_sizes=encoded["vis_feat_sizes"],
                    encoder_hidden_states=encoded["encoder_hidden_states"],
                    prompt=tokens, prompt_mask=mask, hs=hs,
                )
                presence = out["presence_logit_dec"].sigmoid().flatten().float()
                instances = out["pred_logits"].sigmoid().squeeze(-1).float() * presence[:, None]
                for i, prompt_id in enumerate(prompt_ids.tolist()):
                    score = model.fuse_heads(out["semantic_seg"][i, 0], out["pred_masks"][i], instances[i], size)
                    target = scores[class_ids[prompt_id]]
                    torch.maximum(target, score * presence[i], out=target)
                del backbone, encoded, tokens, mask, out, hs, presence, instances, score, target
                buckets += 1
            prediction = labels(scores.clamp_(0, 1).cpu().numpy(), runtime.background).astype(np.uint16)
        return prediction, dict(preview_calls=0, full_image_encoder_calls=1,
                                anchor_decoder_buckets=buckets, full_resolution_prompts=len(class_ids))
    finally:
        model.text_encoder.cache = original_cache


def infer_rows(runtime, rgb, bank, cache, plan, chain):
    """Share the SPE Anchor response and feed the same K3 response into GVRR."""
    model, torch = runtime.model, runtime.torch
    if model.tau <= 0 or model.context.tokens.shape[1] != 0:
        raise ValueError("EXPECTED_FROZEN_SCREENING_AND_EMPTY_CONTEXT_BACKING_BANK")
    started = time.perf_counter()
    runtime.old.numeric_policy(torch, runtime.paths["wrapper"], runtime.contract["numeric_policy"])
    previous = model.text_encoder.cache
    model.text_encoder.cache = dict(cache)
    try:
        torch.cuda.synchronize()
        timings = {}
        outputs = {}
        with ExitStack() as stack:
            stack.enter_context(scoped_bounded_heads(model, query_chunk=8))
            stack.enter_context(scoped_bounded_segmentation(model, prompt_chunk=4))
            outputs["M0"], timings["M0"] = raw_sam3(runtime, rgb)
            model.text_encoder.cache = dict(cache)
            awm_rows, timings["M2"] = run_image(runtime, rgb, {"safe_k3": plan},
                                                selected_methods={"awm", "safe_k3"})
            outputs["M2"] = awm_rows["safe_k3"]
            del awm_rows
            model.text_encoder.cache = dict(cache)
            scores = {}

            def capture(name, response):
                values = response.numpy()
                if name == "safe_k3":
                    if (values.dtype != np.float32 or
                            values.shape != (len(runtime.names), rgb.height, rgb.width) or
                            not np.isfinite(values).all() or values.min() < 0 or values.max() > 1):
                        raise ValueError("SPE_AWM_RESPONSE_INVALID")
                    scores["M3"] = values
                return labels(values, runtime.background).astype(np.uint16)

            with use_k3_replacement_context(runtime.generator, bank, plan):
                spe_rows, timings["M1_M3"] = run_image(runtime, rgb, {"safe_k3": plan},
                    selected_methods={"anchor", "awm", "safe_k3"}, score_transform=capture)
            outputs["M1"] = spe_rows["anchor"]
            outputs["M3"] = spe_rows["safe_k3"]
        begin = time.perf_counter()
        refined = chain(np.asarray(rgb, dtype=np.uint8).copy(), scores["M3"])
        torch.cuda.synchronize()
        timings["M4"] = dict(seconds=time.perf_counter() - begin, GVRR=chain.last_diagnostics)
        outputs["M4"] = labels(refined, runtime.background).astype(np.uint16)
        return outputs, dict(timing=timings, total_seconds=time.perf_counter() - started,
                             full_image_encoder_calls=3, preview_image_encoder_calls=2)
    finally:
        model.text_encoder.cache = previous
