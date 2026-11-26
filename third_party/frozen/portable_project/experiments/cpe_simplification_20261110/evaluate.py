"""CPU-only evaluation of sealed paired CPE predictions.

All registered identities, receipts, predictions, RGBs, and frozen sources pass
the validation barrier before the evaluation manifest or any GT is read. The
metric and GT adapter are the same modules used by cpe_wordnet_sense_20261105.
Outputs form a new immutable snapshot; summary.json is published last.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import uuid

import numpy as np


HERE = Path(__file__).resolve().parent
TTA = HERE.parent / "second_module_sprint" / "tta_formal_20261020"
MODES = ("anchor", "awm")
RGB_KEYS = {"dataset", "dataset_index", "task_id", "rgb_path", "image_sha256", "image_hw"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    raw = Path(path).read_bytes()
    def invalid(value):
        raise ValueError(f"NONFINITE_JSON_VALUE: {value}")
    return json.loads(raw.decode("utf-8-sig"), parse_constant=invalid), digest(raw)


def resolve_path(value, relative_to):
    path = Path(value)
    return path if path.is_absolute() else Path(relative_to) / path


def import_reference(name, filename):
    """Use a distinct module name so this evaluate.py never imports itself."""
    spec = importlib.util.spec_from_file_location(name, TTA / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    old_path = list(sys.path)
    sys.path.insert(0, str(TTA))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = old_path
    return module


def publish_bytes(path, payload):
    """Atomic, exclusive hard-link publication; never replace an old file."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"IMMUTABLE_OUTPUT_EXISTS: {path}")
    temporary = path.with_name(f".{path.name}.tmp.{uuid.uuid4().hex}")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def publish_json(path, value):
    publish_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2,
                                  allow_nan=False) + "\n").encode("utf-8"))


def publish_csv(path, rows):
    if not rows:
        raise ValueError("EMPTY_REPORT_TABLE")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)
    publish_bytes(path, stream.getvalue().encode("utf-8"))


def checked_predictions(path, expected_sha, cells, shape, n):
    raw = Path(path).read_bytes()
    if digest(raw) != expected_sha:
        raise ValueError(f"PREDICTION_SHA256_MISMATCH: {path}")
    with np.load(io.BytesIO(raw), allow_pickle=False) as packed:
        if set(packed.files) != set(cells) or len(packed.files) != len(cells):
            raise ValueError(f"PREDICTION_CELL_ROSTER_MISMATCH: {path}")
        result = {}
        for cell in cells:
            array = packed[cell]
            if (array.dtype != np.dtype("uint16") or array.shape != tuple(shape)
                    or np.any(array >= n)):
                raise ValueError(f"PREDICTION_DTYPE_GEOMETRY_OR_CLASS_ID: {path}:{cell}")
            result[cell] = array
    return result


def checked_ids(values, label, upper=None):
    if not isinstance(values, list) or any(
            type(value) is not int or value < 0 or (upper is not None and value >= upper)
            for value in values):
        raise ValueError(f"INVALID_TRACE_IDS: {label}")
    return set(values)


def checked_cost(trace, label):
    seconds = trace["seconds"]
    peak = trace["peak_cuda_allocated_bytes"]
    if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds) or seconds < 0
            or type(peak) is not int or peak < 0):
        raise ValueError(f"INVALID_COST_RECEIPT: {label}")
    result = dict(seconds=float(seconds), peak_cuda_allocated_bytes=peak)
    for key in ("inference_seconds", "peak_cuda_reserved_bytes",
                "full_image_encoder_calls", "preview_image_encoder_calls"):
        if key in trace:
            value = trace[key]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0
                    or (key != "inference_seconds" and type(value) is not int)):
                raise ValueError(f"INVALID_COST_RECEIPT: {label}:{key}")
            result[key] = value
    return result


def validate(registration_path, prediction_root):
    """Return sealed inputs only after the complete pre-GT validation barrier."""
    registration_path = Path(registration_path).resolve()
    registration, registration_sha = read_json(registration_path)
    arms = registration["arms"]
    if (not isinstance(arms, list) or len(arms) < 2 or arms[0] != "original"
            or len(set(arms)) != len(arms)
            or any(not isinstance(a, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", a) for a in arms)):
        raise ValueError("INVALID_REGISTERED_ARM_ROSTER")
    cells = [f"{arm}_{mode}" for arm in arms for mode in MODES]
    datasets = registration["datasets"]
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError("NO_REGISTERED_DATASETS")
    source_binding = registration["source_binding"]
    paths = registration["runtime_paths"]
    sealed, seen_task_ids = {}, set()
    for dataset, spec in datasets.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", dataset):
            raise ValueError("INVALID_DATASET_NAME")
        rows = spec["rows"]
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"NO_REGISTERED_ROWS: {dataset}")
        folder = Path(prediction_root) / dataset
        identity_path = folder / "identity.json"
        identity, identity_sha = read_json(identity_path)
        if (identity.get("registration_sha256") != registration_sha
                or identity.get("source_binding") != source_binding
                or identity.get("runtime_paths") != paths):
            raise ValueError(f"PREDICTION_SOURCE_OR_REGISTRATION_IDENTITY_MISMATCH: {dataset}")
        if (identity.get("ECD") is not False or identity.get("AWM_frozen") is not True
                or identity.get("inference_GT_read") is not False):
            raise ValueError(f"INFERENCE_PROTOCOL_FLAGS_MISSING_OR_UNSAFE: {dataset}")
        if "arms" in identity and identity["arms"] != arms:
            raise ValueError(f"IDENTITY_ARM_ROSTER_MISMATCH: {dataset}")
        if "dataset" in identity and identity["dataset"] != dataset:
            raise ValueError(f"IDENTITY_DATASET_MISMATCH: {dataset}")
        classes = identity["class_names"]
        if not isinstance(classes, list) or not classes or any(not isinstance(c, str) for c in classes):
            raise ValueError(f"INVALID_CLASS_ORDER: {dataset}")
        prompt_classes = identity.get("class_of_prompt")
        if prompt_classes is not None:
            checked_ids(prompt_classes, dataset + ":class_of_prompt", len(classes))
        entries, seen_indices, seen_images = [], set(), set()
        for row in rows:
            if (set(row) != RGB_KEYS or row["dataset"] != dataset
                    or type(row["dataset_index"]) is not int or row["dataset_index"] < 0
                    or row["task_id"] != f"{dataset}_{row['dataset_index']:06d}"
                    or not isinstance(row["image_hw"], list) or len(row["image_hw"]) != 2
                    or any(type(d) is not int or d <= 0 for d in row["image_hw"])
                    or not re.fullmatch(r"[0-9a-f]{64}", row["image_sha256"])):
                raise ValueError(f"INVALID_RGB_ONLY_REGISTRATION_ROW: {dataset}")
            task = row["task_id"]
            if task in seen_task_ids or row["dataset_index"] in seen_indices or row["image_sha256"] in seen_images:
                raise ValueError(f"DUPLICATE_REGISTERED_SEMANTIC_TASK: {task}")
            seen_task_ids.add(task)
            seen_indices.add(row["dataset_index"])
            seen_images.add(row["image_sha256"])
            receipt_path, prediction_path = folder / f"{task}.json", folder / f"{task}.npz"
            receipt, receipt_sha = read_json(receipt_path)
            if receipt.get("row") != row or receipt.get("identity_sha256") != identity_sha:
                raise ValueError(f"RECEIPT_ROW_OR_IDENTITY_MISMATCH: {task}")
            if "complete" in receipt and receipt["complete"] is not True:
                raise ValueError(f"INCOMPLETE_PREDICTION_RECEIPT: {task}")
            if "GT_USED_IN_INFERENCE" in receipt and receipt["GT_USED_IN_INFERENCE"] is not False:
                raise ValueError(f"RECEIPT_INFERENCE_GT_FLAG_UNSAFE: {task}")
            predictions = checked_predictions(prediction_path, receipt["prediction_file_sha256"],
                                              cells, row["image_hw"], len(classes))
            if "prediction_sha256" in receipt:
                if receipt["prediction_sha256"] != {key: digest(value.tobytes()) for key, value in predictions.items()}:
                    raise ValueError(f"LABEL_ARRAY_SHA256_MISMATCH: {task}")
            traces = receipt["traces"]
            if set(traces) != set(arms):
                raise ValueError(f"INCOMPLETE_TRACE_ROSTER: {task}")
            for arm, trace in traces.items():
                checked_ids(trace["preview_active_classes"], task + ":" + arm, len(classes))
                checked_ids(trace["full_resolution_survivor_prompts"], task + ":" + arm,
                            len(prompt_classes) if prompt_classes is not None else None)
                checked_cost(trace, task + ":" + arm)
                if "numeric_policy" in trace and trace["numeric_policy"] != identity.get("numeric_policy"):
                    raise ValueError(f"TRACE_NUMERIC_POLICY_CHANGED: {task}:{arm}")
            repeat = receipt.get("independent_repeat", {}).get("repeat")
            if repeat is not None:
                checked_cost(repeat, task + ":independent_repeat")
            rgb_path = resolve_path(row["rgb_path"], registration_path.parent)
            if sha(rgb_path) != row["image_sha256"]:
                raise ValueError(f"REGISTERED_RGB_CHANGED: {task}")
            entries.append(dict(row=row, receipt=receipt, receipt_sha256=receipt_sha,
                                prediction_path=prediction_path))
        shared_costs(entries)
        sealed[dataset] = dict(identity=identity, identity_sha256=identity_sha, entries=entries)

    # This verifier hashes the frozen code, assets, adapters and original
    # runtime. Its imports and work are CPU-only; no model is constructed.
    support = import_reference("_cpe_eval_runtime_support", "runtime_support.py")
    contract, verified_binding = support.verify_source(paths, source_binding)
    for dataset, info in sealed.items():
        if info["identity"]["class_names"] != contract["datasets"][dataset]["class_names"]:
            raise ValueError(f"FROZEN_CLASS_CHANNEL_ORDER_MISMATCH: {dataset}")
        if any(info["identity"].get("numeric_policy", {}).get(key) != value
               for key, value in contract.get("numeric_policy", {}).items()):
            raise ValueError(f"FROZEN_NUMERIC_POLICY_MISMATCH: {dataset}")
    source_files = registration.get("source_files", {})
    for name, expected in source_files.items():
        source_path = resolve_path(name, registration_path.parent)
        if sha(source_path) != expected:
            raise ValueError(f"EXPERIMENT_SOURCE_HASH_MISMATCH: {name}")
    if sha(registration_path) != registration_sha:
        raise ValueError("REGISTRATION_CHANGED_DURING_VALIDATION")
    return registration, registration_sha, arms, cells, sealed, verified_binding


def compare_matrices(reference, baseline, revised):
    old, old_iou, old_mask = reference.metric(baseline)
    new, new_iou, new_mask = reference.metric(revised)
    fixed, _, _ = reference.metric(revised, old_mask)
    comparison = dict(original_miou=old, miou=new, delta=new - old,
                      fixed_original_classes_miou=fixed, fixed_delta=fixed - old,
                      original_classes_in_mean=int(old_mask.sum()),
                      classes_in_mean=int(new_mask.sum()),
                      entered=np.flatnonzero(new_mask & ~old_mask).tolist(),
                      exited=np.flatnonzero(old_mask & ~new_mask).tolist())
    return comparison, old_iou, new_iou, old_mask, new_mask


def cost_totals(entries, arms):
    totals = {}
    for arm in arms:
        measured = [checked_cost(item["receipt"]["traces"][arm], arm) for item in entries]
        seconds = sum(m["seconds"] for m in measured)
        totals[arm] = dict(images=len(measured), seconds=seconds,
                           seconds_per_image=seconds / len(measured),
                           peak_cuda_allocated_bytes=max(m["peak_cuda_allocated_bytes"] for m in measured))
        for key in ("inference_seconds", "peak_cuda_reserved_bytes",
                    "full_image_encoder_calls", "preview_image_encoder_calls"):
            if all(key in measurement for measurement in measured):
                values = [measurement[key] for measurement in measured]
                totals[arm][key] = max(values) if key == "peak_cuda_reserved_bytes" else sum(values)
    original_seconds = totals["original"]["seconds"]
    for total in totals.values():
        total["seconds_ratio_over_original"] = total["seconds"] / original_seconds if original_seconds else None
    return totals


def shared_costs(entries):
    """Dataset setup values recur on each row; never sum those row copies."""
    repeats = [checked_cost(item["receipt"]["independent_repeat"]["repeat"], "repeat")
               for item in entries if item["receipt"].get("independent_repeat", {}).get("repeat")]
    result = dict(independent_repeat_count=len(repeats),
                  independent_repeat_seconds=sum(item["seconds"] for item in repeats),
                  independent_repeat_peak_cuda_allocated_bytes=max(
                      (item["peak_cuda_allocated_bytes"] for item in repeats), default=0))
    for key in ("model_init_seconds", "context_construction_seconds"):
        values = sorted({item["receipt"][key] for item in entries if key in item["receipt"]})
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or value < 0 for value in values):
            raise ValueError(f"INVALID_SHARED_COST_RECEIPT: {key}")
        result[key] = values[0] if len(values) == 1 else None
        result[key + "_distinct_observations"] = values
    result["scope"] = "Setup is shared by the dataset runtime and copied into image receipts; one distinct observation is reported once. Multiple observations do not identify launch count or total setup time."
    return result


def evaluate(registration_path, prediction_root, output_root, validate_only=False):
    started = time.perf_counter()
    out = Path(output_root)
    if not validate_only and (out.exists() or out.is_symlink()):
        raise FileExistsError(f"NEW_EVALUATION_SNAPSHOT_REQUIRED: {out}")
    registration, registration_sha, arms, cells, sealed, verified_binding = validate(
        registration_path, prediction_root)
    if validate_only:
        return dict(status="ALL_SEALED_INPUTS_VALID", GT_read=False,
                    datasets={d: len(v["entries"]) for d, v in sealed.items()},
                    registration_sha256=registration_sha)

    # GT access begins only after validate() has returned successfully for all
    # datasets and rows. Do not move manifest reads above this barrier.
    reference = import_reference("_cpe_eval_metrics_reference", "evaluate.py")
    gt_adapter = import_reference("_cpe_eval_gt_reference", "evaluation_gt.py")
    registration_parent = Path(registration_path).resolve().parent
    manifest_path = resolve_path(registration["eval_manifest_path"], registration_parent)
    manifest, manifest_sha = read_json(manifest_path)
    gt_rows = {}
    for row in manifest:
        key = (row["dataset"], row["image_sha256"])
        if key in gt_rows:
            raise ValueError(f"DUPLICATE_GT_MANIFEST_IDENTITY: {key}")
        gt_rows[key] = row
    bundle = resolve_path(registration["bundle_root"], registration_parent)
    if bundle.resolve() != Path(registration["runtime_paths"]["bundle_root"]).resolve():
        raise ValueError("EVALUATION_AND_INFERENCE_BUNDLE_ROOT_DIFFER")

    dataset_rows, class_rows, per_image, all_matrices = [], [], [], {}
    datasets, aggregate_changes = {}, {}
    for dataset, info in sealed.items():
        classes = info["identity"]["class_names"]
        n = len(classes)
        matrices = {cell: np.zeros((n, n), dtype=np.int64) for cell in cells}
        changes = {(arm, mode): Counter() for arm in arms[1:] for mode in MODES}
        exposure = {arm: Counter() for arm in arms}
        for entry in info["entries"]:
            row, receipt = entry["row"], entry["receipt"]
            gt_row = dict(gt_rows[(dataset, row["image_sha256"])])
            if gt_row["num_classes"] != n:
                raise ValueError(f"GT_CLASS_COUNT_MISMATCH: {row['task_id']}")
            if "class_names" in gt_row and gt_row["class_names"] != classes:
                raise ValueError(f"GT_CLASS_ORDER_MISMATCH: {row['task_id']}")
            gt_row["gt_path"] = str(resolve_path(gt_row["gt_path"], manifest_path.parent))
            predictions = checked_predictions(entry["prediction_path"], receipt["prediction_file_sha256"],
                                              cells, row["image_hw"], n)
            gt = gt_adapter.load_gt(gt_row, row["image_hw"], bundle)
            image_matrices = {}
            for cell, prediction in predictions.items():
                matrix, valid = reference.confusion(gt, prediction, n, int(gt_row["ignore_index"]))
                matrices[cell] += matrix
                image_matrices[cell] = matrix
                all_matrices[f"per_image__{row['task_id']}__{cell}"] = matrix
            image_comparisons = {}
            for arm in arms[1:]:
                image_comparisons[arm] = {}
                for mode in MODES:
                    base_key, new_key = f"original_{mode}", f"{arm}_{mode}"
                    counts = reference.corrections(gt, predictions[base_key], predictions[new_key], valid)
                    changes[(arm, mode)].update(counts)
                    # All-ignored images still have valid transition counts;
                    # no undefined per-image mIoU is invented for them.
                    metrics = compare_matrices(reference, image_matrices[base_key], image_matrices[new_key])[0] if valid.any() else None
                    image_comparisons[arm][mode] = dict(metrics=metrics, **counts)
            traces = receipt["traces"]
            preview_base = set(traces["original"]["preview_active_classes"])
            survivor_base = set(traces["original"]["full_resolution_survivor_prompts"])
            prompt_classes = info["identity"].get("class_of_prompt")
            survivor_class_base = {prompt_classes[p] for p in survivor_base} if prompt_classes is not None else None
            admission = {}
            for arm in arms:
                preview = set(traces[arm]["preview_active_classes"])
                survivors = set(traces[arm]["full_resolution_survivor_prompts"])
                detail = dict(preview_classes=len(preview), survivor_prompts=len(survivors),
                              preview_classes_entered=sorted(preview - preview_base),
                              preview_classes_exited=sorted(preview_base - preview),
                              survivor_prompts_entered=sorted(survivors - survivor_base),
                              survivor_prompts_exited=sorted(survivor_base - survivors))
                if prompt_classes is not None:
                    survivor_classes = {prompt_classes[p] for p in survivors}
                    detail.update(survivor_classes=len(survivor_classes),
                                  survivor_classes_entered=sorted(survivor_classes - survivor_class_base),
                                  survivor_classes_exited=sorted(survivor_class_base - survivor_classes))
                admission[arm] = detail
                exposure[arm].update({key: len(value) if isinstance(value, list) else value
                                      for key, value in detail.items()})
            per_image.append(dict(dataset=dataset, task_id=row["task_id"],
                                  registered_dataset_index=row["dataset_index"],
                                  gt_manifest_dataset_index=gt_row["dataset_index"],
                                  image_sha256=row["image_sha256"], image_hw=row["image_hw"],
                                  receipt_sha256=entry["receipt_sha256"],
                                  prediction_sha256=receipt["prediction_file_sha256"],
                                  gt_sha256=gt_row["gt_sha256"], comparisons=image_comparisons,
                                  admission=admission, traces=traces,
                                  arm_order=receipt.get("arm_order"),
                                  independent_repeat=receipt.get("independent_repeat")))

        comparisons = {}
        cost = cost_totals(info["entries"], arms)
        for arm in arms[1:]:
            comparisons[arm] = {}
            for mode in MODES:
                baseline, revised = matrices[f"original_{mode}"], matrices[f"{arm}_{mode}"]
                metric, old_iou, new_iou, old_mask, new_mask = compare_matrices(reference, baseline, revised)
                counts = dict(changes[(arm, mode)])
                if int(revised.trace() - baseline.trace()) != counts["net"]:
                    raise ValueError("TRANSITIONS_AND_CONFUSION_DIAGONALS_DISAGREE")
                if counts["valid_pixels"] != int(baseline.sum()) or counts["net"] != counts["fix"] - counts["break_count"]:
                    raise ValueError("INVALID_PAIRED_TRANSITION_COUNTS")
                comparison = dict(**metric, **counts,
                                  changed_fraction=counts["changed"] / max(counts["valid_pixels"], 1))
                comparisons[arm][mode] = comparison
                aggregate_changes.setdefault((arm, mode), Counter()).update(counts)
                csv_row = dict(dataset=dataset, arm=arm, mode=mode, images=len(info["entries"]), **comparison,
                               original_seconds=cost["original"]["seconds"], seconds=cost[arm]["seconds"],
                               seconds_ratio_over_original=cost[arm]["seconds_ratio_over_original"],
                               original_peak_cuda_allocated_bytes=cost["original"]["peak_cuda_allocated_bytes"],
                               peak_cuda_allocated_bytes=cost[arm]["peak_cuda_allocated_bytes"])
                csv_row["entered"], csv_row["exited"] = json.dumps(metric["entered"]), json.dumps(metric["exited"])
                dataset_rows.append(csv_row)
                for ci, name in enumerate(classes):
                    class_rows.append(dict(dataset=dataset, arm=arm, mode=mode, class_id=ci, class_name=name,
                        gt_pixels=int(baseline[ci].sum()), original_iou=100 * float(old_iou[ci]),
                        iou=100 * float(new_iou[ci]), delta_iou=100 * float(new_iou[ci] - old_iou[ci]),
                        original_in_mean=bool(old_mask[ci]), in_mean=bool(new_mask[ci]),
                        entered=bool(new_mask[ci] and not old_mask[ci]), exited=bool(old_mask[ci] and not new_mask[ci]),
                        original_tp=int(baseline[ci, ci]), tp=int(revised[ci, ci]),
                        original_fp=int(baseline[:, ci].sum() - baseline[ci, ci]),
                        fp=int(revised[:, ci].sum() - revised[ci, ci]),
                        original_fn=int(baseline[ci].sum() - baseline[ci, ci]),
                        fn=int(revised[ci].sum() - revised[ci, ci])))
            comparisons[arm]["awm_interaction_delta"] = comparisons[arm]["awm"]["delta"] - comparisons[arm]["anchor"]["delta"]
        datasets[dataset] = dict(images=len(info["entries"]), classes=n, comparisons=comparisons,
                                 cpe_exposure=exposure, costs=cost,
                                 shared_and_diagnostic_costs=shared_costs(info["entries"]),
                                 numeric_policy=info["identity"].get("numeric_policy"),
                                 identity_sha256=info["identity_sha256"])
        all_matrices.update({f"{dataset}__{cell}": matrix for cell, matrix in matrices.items()})

    macro = {}
    for arm in arms[1:]:
        macro[arm] = {}
        for mode in MODES:
            rows = [value["comparisons"][arm][mode] for value in datasets.values()]
            macro[arm][mode] = {key: float(np.mean([r[key] for r in rows])) for key in (
                "original_miou", "miou", "delta", "fixed_original_classes_miou", "fixed_delta")}
            macro[arm][mode]["global_pixel_counts"] = dict(aggregate_changes[(arm, mode)])
        macro[arm]["awm_interaction_delta"] = macro[arm]["awm"]["delta"] - macro[arm]["anchor"]["delta"]
    all_entries = [entry for info in sealed.values() for entry in info["entries"]]
    summary = dict(schema="CPE_PAIRED_CPU_EVALUATION_V1", status="COMPLETE_REGISTERED_PAIRED",
        complete=True, images=len(all_entries), dataset_count=len(datasets), arms=arms,
        counts={dataset: value["images"] for dataset, value in datasets.items()},
        macro_label=f"Macro{len(datasets)}", macro=macro,
        aggregation="Accumulate a confusion matrix per semantic task; equally average the actual registered task mIoUs. Never image-weighted or pixel-pooled across datasets.",
        fixed_class_definition="For each dataset and mode, use the original arm's union-positive class set for both arms.",
        iou_units="percent; deltas are percentage points", datasets=datasets,
        cost_scope="Each arm trace measures the joint anchor+AWM run. seconds includes CPU label extraction; inference_seconds, when present, ends after CUDA synchronization. Costs repeated in per_dataset mode rows must not be summed across anchor and awm. Setup and diagnostic repeats are reported separately per dataset. No separate standalone wall time is inferred.",
        costs=cost_totals(all_entries, arms), evaluation_seconds=time.perf_counter() - started,
        registration_sha256=registration_sha, gt_manifest_sha256=manifest_sha,
        source_binding_sha256=digest(json.dumps(verified_binding, sort_keys=True, separators=(",", ":")).encode()),
        evaluator_sha256=sha(__file__), reference_metrics_sha256=sha(TTA / "evaluate.py"),
        reference_gt_adapter_sha256=sha(TTA / "evaluation_gt.py"),
        all_receipts_and_sources_verified_before_GT=True, inference_GT_access=False,
        formal_full8=False, independent_test=False,
        scope="Registered paired pilot; existing development images are not an independent test set.")
    out.mkdir(parents=True, exist_ok=False)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **all_matrices)
    publish_bytes(out / "confusions.npz", buffer.getvalue())
    publish_csv(out / "per_dataset.csv", dataset_rows)
    publish_csv(out / "per_class.csv", class_rows)
    publish_json(out / "per_image.json", per_image)
    summary["output_sha256"] = {name: sha(out / name) for name in (
        "confusions.npz", "per_dataset.csv", "per_class.csv", "per_image.json")}
    publish_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, default=HERE / "registration.json")
    parser.add_argument("--predictions-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-only", action="store_true", help="Verify every sealed input and source without opening the evaluation manifest or GT")
    args = parser.parse_args()
    parent = args.registration.resolve().parent
    result = evaluate(args.registration, args.predictions_root or parent / "predictions",
                      args.output or parent / "evaluation", args.validate_only)
    print(json.dumps({key: result[key] for key in (
        "status", "images", "dataset_count", "macro_label", "macro", "GT_read") if key in result},
        ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
