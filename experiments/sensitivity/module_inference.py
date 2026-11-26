"""One shared SPE inference followed by seven independent GVRR passes."""
from contextlib import ExitStack
import shutil
import tempfile
import time

import numpy as np

from ablation_runtime import run_image
from bounded_heads import scoped_bounded_heads
from bounded_segmentation import scoped_bounded_segmentation
from full8_common import sha_array
from sensitivity_context import sweep_context
from tta import labels


METHOD_NAMES = {
    "anchor": "k0",
    "safe_k1": "k1",
    "awm": "k2",
    "safe_k3": "k3",
    "safe_k4": "k4",
    "k3_anchor_weight_025": "k3_alpha025",
    "k3_anchor_weight_075": "k3_alpha075",
}


def infer_rows(runtime, rgb, bank, cache, plan, chain, *, scratch):
    torch, model = runtime.torch, runtime.model
    if model.tau <= 0:
        raise ValueError("FROZEN_EPG_REQUIRED")
    runtime.old.numeric_policy(torch, runtime.paths["wrapper"], runtime.contract["numeric_policy"])
    before = model.text_encoder.cache
    model.text_encoder.cache = dict(cache)
    shape = len(runtime.names), rgb.height, rgb.width
    size = 4 * int(np.prod(shape)) * len(METHOD_NAMES)
    start = time.perf_counter()
    try:
        with ExitStack() as resources:
            spool = None
            values, index, score_hash = {}, {}, {}
            if size > 2 * 1024**3:
                if shutil.disk_usage(scratch).free < size + 1024**3:
                    raise OSError(f"INSUFFICIENT_SENSITIVITY_SCRATCH_BYTES:{size}")
                spool = resources.enter_context(tempfile.TemporaryFile(dir=scratch))

            def capture(name, scores):
                row = METHOD_NAMES[name]
                array = scores.numpy()
                if (array.dtype != np.float32 or array.shape != shape or
                        not np.isfinite(array).all() or array.min() < 0 or array.max() > 1):
                    raise ValueError(f"INVALID_ABLATION_SCORE:{row}")
                score_hash[row] = sha_array(array)
                if spool is None:
                    values[row] = array
                else:
                    index[row] = spool.tell()
                    np.save(spool, array, allow_pickle=False)
                return labels(array, runtime.background).astype(np.uint16)

            with ExitStack() as inference:
                inference.enter_context(scoped_bounded_heads(model, query_chunk=8))
                inference.enter_context(scoped_bounded_segmentation(model, prompt_chunk=4))
                inference.enter_context(sweep_context(runtime.generator, bank))
                _, trace = run_image(runtime, rgb, {"safe_k3": plan, "safe_k4": bank.selected_prompts},
                    selected_methods=set(METHOD_NAMES), score_transform=capture)
            if set(score_hash) != set(METHOD_NAMES.values()):
                raise ValueError("SENSITIVITY_CAPTURE_MISSING_METHOD")
            image = np.asarray(rgb, dtype=np.uint8).copy()
            final, gvrr_seconds = {}, {}
            done = {}
            for row in METHOD_NAMES.values():
                key = score_hash[row]
                if key in done:
                    final[row] = final[done[key]]
                    gvrr_seconds[row] = 0.0
                    continue
                if spool is None:
                    scores = values.pop(row)
                else:
                    spool.seek(index[row])
                    scores = np.load(spool, allow_pickle=False)
                    if sha_array(scores) != key:
                        raise ValueError("RELOADED_SCORE_HASH_DIFFERS")
                begin = time.perf_counter()
                refined = chain(image, scores)
                torch.cuda.synchronize()
                gvrr_seconds[row] = time.perf_counter() - begin
                final[row] = labels(refined, runtime.background).astype(np.uint16)
                done[key] = row
                del scores, refined
            return final, dict(timing=trace, total_seconds=time.perf_counter() - start,
                               pre_GVRR_score_sha256=score_hash, GVRR_seconds=gvrr_seconds,
                               GVRR_calls=len(done), score_staging="temporary_disk" if spool is not None else "cpu_memory")
    finally:
        model.text_encoder.cache = before
