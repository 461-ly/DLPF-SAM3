"""One source-derived FGS schedule mapping, three shared continuous readouts.

Source lambda900 is mapped to OpenCV initial lambda900*8/21, as verified in
the real author MEX. All previous OpenCV900 results remain untouched.
No real-cache evaluation is performed by --qualify.
"""
import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import argparse
import hashlib
import importlib.util
from pathlib import Path
import platform
import sys
import time
import numpy as np
import operators as op

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("_fgs_author_schedule_pairing", HERE / "evaluate.py")
driver = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(driver)
core = driver.core
OUT = HERE / "paired_fgs_author_mapping_dev800"
SCOPE = HERE / "FGS_AUTHOR_MAPPING_SCOPE_20261023.json"
AUDIT = HERE / "FGS_AUTHOR_LAMBDA_MAPPING_20261023.json"
PROOF = OUT / "NUMERICAL_TESTS.json"
STRENGTHS = (1., .25, .5)
METHODS = ("native", "fgs_author_mapped_s1", "fgs_author_mapped_s025", "fgs_author_mapped_s05", "disabled_identity")
MAPPED_LAMBDA = 1.5 * 900. * 4.**2 / (4.**3 - 1.)
RULE = dict(lambda_author=900., lambda_initial=MAPPED_LAMBDA, sigma_color_uint8=25.5,
            iterations=3, lambda_attenuation=.25, guide="original RGB uint8",
            output="continuous FP32 independently filtered channels", strengths=STRENGTHS)
RANGE_TOLERANCE = 1e-4


def runtime_identity():
    return dict(python=platform.python_version(), executable=sys.executable,
                numpy=np.__version__, cv2=op.cv2.__version__)


def build(rgb):
    return op.cv2.ximgproc.createFastGlobalSmootherFilter(rgb, MAPPED_LAMBDA, 25.5, .25, 3)


def filtered_channel(operator, source):
    refined = operator.filter(source)
    if refined.dtype != np.float32 or refined.shape != source.shape or not np.isfinite(refined).all():
        raise FloatingPointError("FGS_MAPPED_INVALID_OUTPUT_NO_FALLBACK")
    lo, hi = float(refined.min()), float(refined.max())
    if lo < -RANGE_TOLERANCE or hi > 1. + RANGE_TOLERANCE:
        raise FloatingPointError(("FGS_MAPPED_EXCESSIVE_RANGE_NO_RESCUE", lo, hi))
    diagnostic = dict(raw_min=lo, raw_max=hi, below_zero=int((refined < 0).sum()),
                      above_one=int((refined > 1).sum()),
                      max_undershoot=max(0., -lo), max_overshoot=max(0., hi-1.))
    return np.clip(refined, 0., 1.), diagnostic


def produce(scores, rgb, background, enabled=True):
    if not enabled:
        native = op.frozen_decision(scores, background)
        return [native.copy() for _ in STRENGTHS], {}, {}
    if scores.dtype != np.float32 or scores.shape[1:] != rgb.shape[:2] or rgb.dtype != np.uint8:
        raise ValueError("Aligned original RGB and bounded float32 AWM required")
    if not np.isfinite(scores).all() or scores.min() < 0. or scores.max() > 1.:
        raise ValueError("Invalid original AWM response")
    started = time.perf_counter()
    operator = build(rgb)
    timing = dict(guide_seconds=time.perf_counter()-started, filter_seconds=0., decision_seconds=0.)
    predictions = [np.zeros(scores.shape[1:], np.int16) for _ in STRENGTHS]
    maxima = [np.zeros(scores.shape[1:], np.float32) for _ in STRENGTHS]
    diagnostics = dict(active_channels=0, zero_channels_skipped=0, raw_min=1., raw_max=0.,
                       below_zero=0, above_one=0, max_undershoot=0., max_overshoot=0.)
    for cid, source in enumerate(scores):
        if not np.any(source):
            diagnostics["zero_channels_skipped"] += 1
            continue
        started = time.perf_counter()
        filtered, diag = filtered_channel(operator, source)
        timing["filter_seconds"] += time.perf_counter()-started
        diagnostics["active_channels"] += 1
        diagnostics["raw_min"] = min(diagnostics["raw_min"], diag["raw_min"])
        for key in ("raw_max", "max_overshoot", "max_undershoot"):
            diagnostics[key] = max(diagnostics[key], diag[key])
        for key in ("below_zero", "above_one"):
            diagnostics[key] += diag[key]
        started = time.perf_counter()
        for strength, pred, maximum in zip(STRENGTHS, predictions, maxima):
            response = filtered if strength == 1. else (1.-strength)*source+strength*filtered
            better = response > maximum
            pred[better], maximum[better] = cid, response[better]
        timing["decision_seconds"] += time.perf_counter()-started
    if diagnostics["active_channels"] == 0:
        diagnostics["raw_min"] = 0.
    if background is not None:
        for pred, maximum in zip(predictions, maxima):
            pred[maximum < .4] = background
    return predictions, timing, diagnostics


def dense_reference(source, rgb):
    """FP64 exact tridiagonal systems per axis, same mapped3-pass schedule.

    Independent dense linear solves validate geometry, weight, initial lambda
    and finite-line boundaries. This is not a claim of FP32 bit equality.
    """
    guidance = rgb.astype(np.float64)
    result = source.astype(np.float64)
    for lam in (MAPPED_LAMBDA, MAPPED_LAMBDA*.25, MAPPED_LAMBDA*.25*.25):
        for axis in (1, 0):
            image = result if axis == 1 else result.T
            guide = guidance if axis == 1 else guidance.transpose(1, 0, 2)
            rows, width = image.shape
            output = np.empty_like(image)
            for y in range(rows):
                weights = np.exp(-np.linalg.norm(guide[y, 1:]-guide[y, :-1], axis=-1)/25.5)
                matrix = np.eye(width)
                for x, weight in enumerate(weights):
                    coef = lam*weight
                    matrix[x, x] += coef
                    matrix[x+1, x+1] += coef
                    matrix[x, x+1] -= coef
                    matrix[x+1, x] -= coef
                output[y] = np.linalg.solve(matrix, image[y])
            result = output if axis == 1 else output.T
    return result


def qualify():
    scope = core.load(SCOPE)
    assert scope["lambda_opencv"] == MAPPED_LAMBDA and scope["strengths"] == list(STRENGTHS)
    rng = np.random.default_rng(20260917)
    checks = []
    for kind in ("flat_RGB", "random_RGB", "edge_RGB"):
        shape = (9, 13)
        rgb = rng.integers(0, 256, (*shape, 3), np.uint8)
        if kind != "random_RGB":
            rgb[:] = 0
            if kind == "edge_RGB":
                rgb[:, 6:] = 255
        scores = rng.random((6, *shape), dtype=np.float32)
        scores[2] = 0.
        scores[5] = scores[1]
        before = core.digest(scores, rgb)
        for values in (scores, rgb):
            values.setflags(write=False)
        operator = build(rgb)
        materialized = np.stack([filtered_channel(operator, s)[0] for s in scores])
        reference = dense_reference(scores[0], rgb)
        error = float(np.max(np.abs(materialized[0]-reference)))
        np.testing.assert_allclose(materialized[0], reference, atol=2e-5, rtol=2e-5)
        np.testing.assert_array_equal(materialized[2], np.zeros_like(scores[2]))
        for bg in (None, 0):
            actual, _, _ = produce(scores, rgb, bg)
            for strength, pred in zip(STRENGTHS, actual):
                continuous = materialized if strength == 1. else (1.-strength)*scores+strength*materialized
                np.testing.assert_array_equal(pred, op.frozen_decision(continuous, bg))
            disabled, _, _ = produce(scores, rgb, bg, enabled=False)
            for pred in disabled:
                np.testing.assert_array_equal(pred, op.frozen_decision(scores, bg))
        assert before == core.digest(scores, rgb)
        checks.append(dict(kind=kind, dense_FP64_reference_max_error=error,
                           materialized_labels_exact=True, disabled_exact=True, immutable=True))
    # Preserve any threshold roundoff, while requiring identical streamed and
    # materialized decisions under the original comparator.
    threshold, boundary_checks = np.float32(.4), []
    rgb = np.zeros((9, 13, 3), np.uint8)
    for value in (np.nextafter(threshold, np.float32(0.)), threshold,
                  np.nextafter(threshold, np.float32(1.))):
        source = np.zeros((3, 9, 13), np.float32)
        source[1] = value
        native = op.frozen_decision(source, 0)
        operator = build(rgb)
        filtered = np.stack([filtered_channel(operator, s)[0] for s in source])
        predictions, _, _ = produce(source, rgb, 0)
        for strength, pred in zip(STRENGTHS, predictions):
            response = filtered if strength == 1. else (1.-strength)*source+strength*filtered
            np.testing.assert_array_equal(pred, op.frozen_decision(response, 0))
            boundary_checks.append(dict(value=float(value), strength=strength,
                                        changed_from_native=int((pred != native).sum()), threshold_snapped=False))
    core.save(PROOF, dict(passed=True, GT_read=False, real_cache_read=False, GPU_used=False,
        source_sha256=core.sha256(Path(__file__)), operator_sha256=core.sha256(HERE / "operators.py"),
        scope_sha256=core.sha256(SCOPE), audit_sha256=core.sha256(AUDIT), runtime=runtime_identity(),
        rule=RULE, synthetic_checks=checks, BG04_boundary_checks=boundary_checks))
    print("FGS_AUTHOR_MAPPING_CPU_SYNTHETIC_QUALIFIED", checks, flush=True)


def register(paths, device):
    assert device == "cpu"
    proof = core.load(PROOF)
    assert proof["passed"] and proof["GT_read"] is False and proof["real_cache_read"] is False
    assert proof["source_sha256"] == core.sha256(Path(__file__))
    assert proof["operator_sha256"] == core.sha256(HERE / "operators.py")
    assert proof["scope_sha256"] == core.sha256(SCOPE) and proof["audit_sha256"] == core.sha256(AUDIT)
    assert proof["runtime"] == runtime_identity()
    ev = Path(paths["evidence_root"])
    files = [Path(__file__), HERE / "operators.py", HERE / "evaluate.py", driver.OLD / "evaluate.py",
             PROOF, SCOPE, AUDIT, HERE / "paired_dev800/registration.json", HERE / "paired_dev800/summary.json",
             core.SPRINT / "fp16_dev800_research/gt_protocol_adapter.py", core.REFERENCE / "registration.json",
             Path(op.cv2.__file__).parent / "cv2.pyd"]
    reg = dict(methods=METHODS, strengths=STRENGTHS, rules=RULE,
        sources={str(p): core.sha256(p) for p in files}, runtime=runtime_identity(),
        roster_sha256=core.sha256(ev / "manifests/roster.json"),
        eval_manifest_sha256=core.sha256(ev / "manifests/eval_manifest.json"),
        GT_in_inference=False, new_models=0, new_SAM3_forwards=0, formal_full8=False,
        independent_validation=False, device="cpu", smoke_indices=list(core.SMOKE),
        expected_native_macro8=63.430228006181075,
        scope="One author-schedule mapping plus3 fixed residual readouts; no GT performance gate before800",
        source_precision="Original server FP16 AWM responses stored FP32; unchanged original S/y/RGB",
        postprocess_precision="Pinned OpenCV4.13 CPU FP32 with same RGB and same mapped filter for all3 rows")
    core.save(OUT / "registration.json", reg)
    return reg, hashlib.sha256(core.v8.canonical_bytes(reg)).hexdigest()


def infer(scores, native, rgb, background, device):
    assert device == "cpu" and scores.shape[1:] == native.shape == rgb.shape[:2]
    before = core.digest(scores, native, rgb)
    for values in (scores, native, rgb):
        values.setflags(write=False)
    np.testing.assert_array_equal(op.frozen_decision(scores, background), native)
    candidates, timing, diagnostics = produce(scores, rgb, background)
    disabled, _, _ = produce(scores, rgb, background, enabled=False)
    for pred in disabled:
        np.testing.assert_array_equal(pred, native)
    predictions = [native, *candidates, disabled[0]]
    for pred in predictions:
        assert pred.shape == native.shape and 0 <= pred.min() and pred.max() < len(scores)
        pred.setflags(write=False)
    assert before == core.digest(scores, native, rgb)
    core.save(OUT / "filter_diagnostics" / f"{before}.json", dict(
        source_digest=before, diagnostics=diagnostics, GT_read=False, threshold_snapped=False))
    return predictions, timing, before, 0


def save(path, value):
    if Path(path) == OUT / "SMOKE.json":
        value = dict(value)
        seconds = [sum(r["timings"].values()) for r in value["rows"]]
        value["cost_gate"] = dict(passed=max(seconds) <= 15.,
            max_combined_three_candidate_seconds=max(seconds), mean_combined_three_candidate_seconds=float(np.mean(seconds)),
            max_limit=15., scope="One shared guide/filter plus3 continuous-response readouts")
        value["status"] = "CPU_NO_GT_8_IMAGE_PASS" if value["cost_gate"]["passed"] else "COST_DEFERRED_NOT_ACCURACY_FAILURE"
    if Path(path) == OUT / "summary.json":
        value = dict(value, status="COMPLETE_FP16_DEV800_FGS_AUTHOR_SCHEDULE_MAPPING", CPU_only=True,
            process_peak_rss_bytes=driver.psutil.Process().memory_info().peak_wset,
            scope="Consumed development cohort; source-derived mapping control, not independent validation or Full8")
        value.pop("rgb_minus_constant_delta", None)
        value.pop("rgb_minus_constant_fixed_delta", None)
    if Path(path) == OUT / "per_image.json":
        value = [dict(r, pairwise_field_definition="Inherited pair is mapped raw vs mapped0.5, not RGB ablation") for r in value]
    driver.old_save(path, value)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--qualify", action="store_true")
    group.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.qualify:
        qualify()
        return
    if not args.smoke:
        smoke = core.load(OUT / "SMOKE.json")
        assert smoke["all8_pass"] and not smoke["GT_read"] and smoke["cost_gate"]["passed"]
    driver.OUT = OUT
    core.OUT, core.METHODS = OUT, METHODS
    core.register, core.infer, core.save = register, infer, save
    core.main(args.smoke, "cpu")
    if args.smoke:
        assert core.load(OUT / "SMOKE.json")["cost_gate"]["passed"]


if __name__ == "__main__":
    main()
