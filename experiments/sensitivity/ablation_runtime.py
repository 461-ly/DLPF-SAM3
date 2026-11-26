"""RGB-only paired ablations over the frozen ActiveSAM-v2/AWM runtime."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import time

import numpy as np


WEIGHT_ROWS = {"anchor_weight_025": 0.25, "anchor_weight_075": 0.75}
K3_WEIGHT_ROWS = {"k3_anchor_weight_025": 0.25, "k3_anchor_weight_075": 0.75}
CANONICAL_ROWS = ("anchor", "mean", "awm")


def _schedule(plan, active, allowed, slots):
    """Preserve frozen order and bucket membership, including absent classes."""
    return tuple(tuple((c, plan[c][slot]) for c in active if c in allowed and len(plan[c]) > slot)
                 for slot in slots)


def _signature(schedule):
    payload = json.dumps(schedule, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _decode(generator, state, schedule, shape):
    result = {}
    bucket_size = generator.model.bucket_size
    calls = []
    for specs in schedule:
        calls.append(0)
        for start in range(0, len(specs), bucket_size):
            batch = list(specs[start:start + bucket_size])
            output = generator._decode_external(state, batch, shape)
            if [(c, text) for c, text, _, _ in output] != batch:
                raise RuntimeError("AUXILIARY_DECODER_ORDER_CHANGED")
            for c, _, score, _ in output:
                result.setdefault(c, []).append(score)
            calls[-1] += 1
    return result, calls


def _weighted_map(anchor, auxiliaries, anchor_weight):
    output = anchor * anchor_weight
    weight = (1.0 - anchor_weight) / len(auxiliaries)
    for score in auxiliaries:
        output = output + weight * score.to(anchor)
    return output.clamp(0.0, 1.0)


def _sensitivity(canonical, anchor, decoded, new_weight, count):
    """Leave the formal result unchanged on classes without an applicable intervention."""
    output = canonical.clone()
    for c, maps in decoded.items():
        if len(maps) >= max(count, 2):
            output[c] = _weighted_map(anchor[c], maps[:count], new_weight)
    return output


def _labels(score, background):
    if (score.ndim != 3 or min(score.shape) < 1 or not score.is_floating_point()
            or score.element_size() != 4 or background not in (None, 0)):
        raise ValueError("INVALID_FLOAT32_CLASS_RESPONSE_OR_BACKGROUND")
    low, high = score.aminmax()
    low, high = float(low), float(high)
    if not (math.isfinite(low) and math.isfinite(high) and 0.0 <= low <= high <= 1.0):
        raise ValueError("INVALID_PRE_ECD_ABLATION_RESPONSE")
    winners, ids = score.max(dim=0)
    if background is not None:
        ids.masked_fill_(winners < 0.4, background)
    return ids.detach().cpu().numpy().astype(np.uint16)


def _sha_array(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def _prediction(name, score, background, score_transform):
    """Optionally refine continuous responses before the one label decision.

    A transform may return a tensor response or an already-decided CPU uint16
    label map. Its private CPU tensor cannot mutate responses shared by other
    rows or add a whole response copy to peak GPU memory.
    The original path intentionally retains exactly the original label call.
    """
    if score_transform is None:
        return _labels(score, background)
    result = score_transform(name, score.detach().to(device="cpu", copy=True))
    if isinstance(result, np.ndarray):
        if (result.shape != tuple(score.shape[1:]) or result.dtype != np.uint16
                or int(result.max()) >= score.shape[0]):
            raise ValueError(f"INVALID_TRANSFORMED_LABEL_MAP:{name}")
        return result
    if tuple(result.shape) != tuple(score.shape):
        raise ValueError(f"INVALID_TRANSFORMED_RESPONSE_SHAPE:{name}")
    return _labels(result, background)


def _support(plan, active, schedule, applied_counts=None):
    planned = Counter(len(plan[c]) for c in active)
    actual = Counter(c for slot in schedule for c, _ in slot)
    realized = Counter(actual.get(c, 0) for c in active)
    details = dict(planned_by_aux_count={str(k): planned[k] for k in sorted(planned)},
                   decoded_by_aux_count={str(k): realized[k] for k in sorted(realized)},
                   decoded_aux_prompts=sum(actual.values()), schedule_sha256=_signature(schedule))
    if applied_counts is not None:
        details["intervened_active_classes"] = applied_counts
    return details


def _validate_plans(formal, plans):
    classes = set(formal)
    if any(len(texts) > 2 for texts in formal.values()):
        raise ValueError("FROZEN_AWM_MAX_TWO_AUXILIARIES_REQUIRED")
    if set(plans) & (set(CANONICAL_ROWS) | set(WEIGHT_ROWS)):
        raise ValueError("RESERVED_ABLATION_METHOD_NAME")
    for name, plan in plans.items():
        if set(plan) != classes:
            raise ValueError(f"PROMPT_PLAN_CLASS_ID_MISMATCH:{name}")
        for c, entries in plan.items():
            base = list(formal[c])
            entries = list(entries)
            if any(not isinstance(q, str) or not q.strip() for q in entries) or len(set(entries)) != len(entries):
                raise ValueError(f"PROMPT_PLAN_INVALID_TEXT:{name}:{c}")
            if name == "hard_sdg_top2":
                good = entries == base
            elif name == "safe_k1":
                good = entries == base[:1]
            elif name == "safe_k3":
                good = entries[:2] == base and len(entries) <= len(base) + (len(base) == 2)
            elif name == "safe_k4":
                good = entries[:len(base)] == base and len(entries) <= (4 if len(base) == 2 else len(base))
            else:
                good = len(entries) == len(base) and (len(base) == 2 or entries == base)
            if not good:
                raise ValueError(f"PROMPT_PLAN_CHANGES_UNMATCHED_BUDGET_OR_FROZEN_ORDER:{name}:{c}")


def _run_shared(runtime, rgb, plans, analysis, score_audit, *, selected_methods=None, score_transform=None):
    from abcd.fusion import fuse_per_class

    model, torch = runtime.model, runtime.torch
    generator = runtime.generator
    height, width = rgb.height, rgb.width
    shape = (height, width)
    num_prompts = len(model.prompts)
    formal = generator.selected_prompts
    predictions, methods = {}, {}
    calls, computed_rows = [], {}
    wanted = lambda name: selected_methods is None or name in selected_methods
    predict = lambda name, score: _prediction(name, score, runtime.background, score_transform)

    with torch.inference_mode(), torch.autocast(model.device.type, dtype=torch.bfloat16):
        prompt_maps = torch.zeros(num_prompts, height, width, device=model.device)
        prompt_presence = torch.zeros(num_prompts, device=model.device)
        admitted = (model.admit(model.preview(rgb)) if model.tau > 0 else
                    torch.arange(num_prompts, device=model.device))
        state = model.processor.set_image(rgb)
        anchor_calls = 0
        for prompt_ids in admitted.split(model.bucket_size):
            model.decode_prompts(state, prompt_ids, prompt_maps, prompt_presence)
            anchor_calls += 1
        anchor = model.max_over_aliases(prompt_maps * prompt_presence[:, None, None])
        active = model.class_of_prompt[admitted].unique()
        allowed = set(model.class_of_prompt[prompt_maps.flatten(1).amax(1) > 0].unique().tolist())
        active_ids = active.tolist()
        anchor_cache = dict(model.text_encoder.cache)
        del prompt_maps, prompt_presence

        baseline_schedule = _schedule(formal, active_ids, allowed, range(2))
        auxiliaries, buckets = _decode(generator, state, baseline_schedule, shape)
        calls.append(dict(decoded_for="awm", slot_buckets=buckets,
                          schedule_sha256=_signature(baseline_schedule)))
        awm = fuse_per_class(anchor, auxiliaries, active)
        anchor = anchor.float().clamp(0.0, 1.0)
        awm = awm.float().clamp(0.0, 1.0)
        if score_audit is not None:
            # Snapshot BEFORE a postprocessor or label decision. Diagnostics
            # compare the frozen response route, never its refined prediction.
            score_audit.update(anchor=anchor.detach().cpu().numpy().copy(), awm=awm.detach().cpu().numpy().copy())
        if wanted("anchor"):
            predictions["anchor"] = predict("anchor", anchor)
            methods["anchor"] = _support({c: () for c in formal}, active_ids, ())
        predictions["awm"] = predict("awm", awm)
        methods["awm"] = _support(formal, active_ids, baseline_schedule)
        if wanted("mean"):
            equal = anchor.clone()
            for c, maps in auxiliaries.items():
                # Compute exact equal coefficients for every available branch.
                # In the two-auxiliary case this avoids deriving one third via 1 - 1/3.
                total = anchor[c].clone()
                for score in maps:
                    total.add_(score.to(total))
                equal[c] = (total / (1 + len(maps))).clamp(0.0, 1.0)
            predictions["mean"] = predict("mean", equal)
            del equal
            methods["mean"] = methods["awm"]

        if analysis:
            two = sum(len(maps) == 2 for maps in auxiliaries.values())
            for name, weight in WEIGHT_ROWS.items():
                if wanted(name):
                    predictions[name] = predict(name, _sensitivity(awm, anchor, auxiliaries, weight, 2))
                    methods[name] = dict(methods["awm"], intervened_active_classes=two)
            if wanted("safe_k1"):
                k1_plan = plans.get("safe_k1", {c: texts[:1] for c, texts in formal.items()})
                # Reuse frozen one-auxiliary fusion, including the exact 0Q/1Q fallbacks.
                k1 = fuse_per_class(anchor, {c: maps[:1] for c, maps in auxiliaries.items()}, active)
                predictions["safe_k1"] = predict("safe_k1", k1)
                del k1
                methods["safe_k1"] = _support(k1_plan, active_ids, _schedule(k1_plan, active_ids, allowed, range(1)), two)
            if "safe_k3" in plans and wanted("safe_k3"):
                k3_plan = plans["safe_k3"]
                schedule = _schedule(k3_plan, active_ids, allowed, range(2, 3))
                third, buckets = _decode(generator, state, schedule, shape)
                calls.append(dict(decoded_for="safe_k3", slot_offset=2, slot_buckets=buckets,
                                  schedule_sha256=_signature(schedule)))
                for c, maps in third.items():
                    if len(auxiliaries[c]) != 2 or len(maps) != 1:
                        raise RuntimeError("K3_CANONICAL_PREFIX_MISMATCH")
                    auxiliaries[c].extend(maps)
                k3_scores = _sensitivity(awm, anchor, auxiliaries, 0.5, 3)
                predictions["safe_k3"] = predict("safe_k3", k3_scores)
                methods["safe_k3"] = _support(k3_plan, active_ids, baseline_schedule + schedule, len(third))
                for name, weight in K3_WEIGHT_ROWS.items():
                    if selected_methods is not None and wanted(name):
                        changed = _sensitivity(k3_scores, anchor, auxiliaries, weight, 3)
                        predictions[name] = predict(name, changed)
                        methods[name] = dict(methods["safe_k3"], anchor_weight=weight,
                                             affected_classes_with_three_valid_auxiliaries=len(third))
                        del changed
                del third
            if "safe_k4" in plans and wanted("safe_k4"):
                if "safe_k3" not in plans or not wanted("safe_k3"):
                    raise RuntimeError("K4_REQUIRES_PAIRED_K3_PREFIX")
                k4_plan = plans["safe_k4"]
                fourth_schedule = _schedule(k4_plan, active_ids, allowed, range(3, 4))
                fourth, fourth_buckets = _decode(generator, state, fourth_schedule, shape)
                calls.append(dict(decoded_for="safe_k4", slot_offset=3, slot_buckets=fourth_buckets,
                                  schedule_sha256=_signature(fourth_schedule)))
                for c, maps in fourth.items():
                    if len(auxiliaries[c]) != 3 or len(maps) != 1:
                        raise RuntimeError("K4_CANONICAL_PREFIX_MISMATCH")
                    auxiliaries[c].extend(maps)
                predictions["safe_k4"] = predict("safe_k4", _sensitivity(k3_scores, anchor, auxiliaries, 0.5, 4))
                methods["safe_k4"] = _support(k4_plan, active_ids,
                    baseline_schedule + schedule + fourth_schedule, len(fourth))
                del fourth
        del auxiliaries, awm

        computed_rows[baseline_schedule] = "awm"
        for name, plan in plans.items():
            if name in ("safe_k1", "safe_k3", "safe_k4") or not wanted(name):
                continue
            schedule = _schedule(plan, active_ids, allowed, range(2))
            reused = computed_rows.get(schedule)
            if reused is None:
                # Start each competing prompt strategy with the same post-Anchor
                # cache. One strategy's text misses cannot alter another's FP16 batches.
                model.text_encoder.cache = dict(anchor_cache)
                decoded, buckets = _decode(generator, state, schedule, shape)
                predictions[name] = predict(name, fuse_per_class(anchor, decoded, active))
                del decoded
                computed_rows[schedule] = name
                calls.append(dict(decoded_for=name, slot_buckets=buckets, schedule_sha256=_signature(schedule)))
            else:
                predictions[name] = predictions[reused]
            changed = sum(c in allowed and set(plan[c]) != set(formal[c]) for c in active_ids)
            methods[name] = dict(_support(plan, active_ids, schedule, changed), reused_prediction_from=reused)

    return predictions, dict(active_class_ids=active_ids, auxiliary_eligible_class_ids=sorted(allowed),
        preview_calls=int(model.tau > 0), full_image_encoder_calls=1, anchor_decoder_buckets=anchor_calls,
        auxiliary_decode_schedules=calls, methods=methods,
        method_support_scope="logical per-row auxiliary coverage; actual shared decode calls are listed separately")


def run_image(runtime, rgb, prompt_plans=None, *, analysis=True, exact_check=False,
              selected_methods=None, score_transform=None):
    """Run one RGB, optionally comparing its canonical branch to the original generator.

    The inference call never consumes GT. Each input starts from the same model
    text cache, RNG, EPG and CPE state. The only shared auxiliary predictions
    come from identical per-slot schedules or the fixed Q prefix used for K.
    Optional selected rows must include the shared canonical ``awm`` row.
    """
    if rgb.mode != "RGB":
        raise ValueError("EXPLICIT_RGB_REQUIRED")
    plans = {} if prompt_plans is None else prompt_plans
    if plans and not analysis:
        raise ValueError("CORRUPTION_MODE_ACCEPTS_CANONICAL_ROWS_ONLY")
    _validate_plans(runtime.generator.selected_prompts, plans)
    if selected_methods is not None:
        selected_methods = frozenset(selected_methods)
        available = set(CANONICAL_ROWS) | (set(WEIGHT_ROWS) | {"safe_k1"} | set(plans) if analysis else set())
        if analysis and "safe_k3" in plans and "safe_k3" in selected_methods:
            available |= set(K3_WEIGHT_ROWS)
        if "awm" not in selected_methods or not selected_methods <= available:
            raise ValueError("INVALID_SELECTED_ABLATION_METHODS")
    model, torch = runtime.model, runtime.torch
    original_cache = model.text_encoder.cache
    runtime.start_image()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        model.text_encoder.cache = dict(original_cache)
        shared_scores = {} if exact_check else None
        predictions, details = _run_shared(runtime, rgb, plans, analysis, shared_scores,
            selected_methods=selected_methods, score_transform=score_transform)
        torch.cuda.synchronize()
        details["seconds"] = time.perf_counter() - start
        details["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
        details["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        details["prediction_sha256"] = {k: _sha_array(v) for k, v in predictions.items()}
        details["exact_check"] = {"status": "NOT_RUN"}
        if exact_check:
            from numeric_diagnostics import compare_independent_scores, require_comparable
            from tta import labels as frozen_labels

            # The reference starts from the same entering state but never
            # contributes auxiliary responses to an ablation prediction.
            runtime.start_image()
            model.text_encoder.cache = dict(original_cache)
            reference = runtime.generator(rgb, (rgb.height, rgb.width))
            reference_scores = {"anchor": reference.baseline, "awm": reference.awm}
            checks = {}
            for name, score in reference_scores.items():
                expected_scores = score.detach().cpu().numpy()
                expected = frozen_labels(expected_scores, runtime.background)
                observed = (predictions[name] if score_transform is None and name in predictions else
                            frozen_labels(shared_scores[name], runtime.background))
                check = compare_independent_scores(expected_scores, shared_scores[name], expected, observed,
                    context=f"{runtime.dataset}:{name}:frozen_generator_vs_shared_route")
                check.update(reference_score_sha256=_sha_array(expected_scores),
                             observed_score_sha256=_sha_array(shared_scores[name]))
                checks[name] = check
                require_comparable(check)
            reference_ids = reference.active.tolist()
            if reference_ids != details["active_class_ids"]:
                raise RuntimeError(f"SMOKE_ACTIVE_IDS_CHANGED:{reference_ids}:{details['active_class_ids']}:{checks}")
            details["exact_check"] = dict(status="PASS", check_kind="INDEPENDENT_FP16_NUMERICAL_DIAGNOSTIC",
                diagnostics=checks, active_ids_exact=True, additional_full_image_encoder_calls=1)
    finally:
        model.text_encoder.cache = original_cache
    return predictions, details
