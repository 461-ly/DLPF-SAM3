"""Evaluate sealed labels against the registered GT; reuse frozen metrics."""
from collections import Counter
from pathlib import Path
import uuid

import numpy as np

from a10_bootstrap import progress, lease
from full8_common import ARMS, TOP4, TTA, expected_counts, inspect_dataset, load, publish, registration, save_npz, sha
from runtime_support import import_file


K_METHODS = ("k0", "k1", "k2", "k3", "k4")
REFERENCES = {arm: ("k0" if arm in K_METHODS else "k3") for arm in ARMS}
COMPARISONS = tuple((REFERENCES[arm], arm) for arm in ARMS)


def evaluate(regfile, predictions, out, datasets=None):
    regfile, predictions, out = (Path(p).absolute() for p in (regfile, predictions, out))
    reg = registration(regfile)
    if reg["scope_id"] == "smoke" or predictions != regfile.parent / "predictions":
        raise ValueError("EVALUATION_REQUIRES_REGISTERED_PERFORMANCE_PREDICTIONS")
    counts = expected_counts(reg)
    chosen = tuple(datasets or counts)
    if len(set(chosen)) != len(chosen) or set(chosen) not in (set(counts), set(TOP4)):
        raise ValueError("EVALUATION_REQUIRES_COMPLETE_REGISTERED_SCOPE_OR_FROZEN_TOP4")
    if not set(chosen).issubset(counts):
        raise ValueError("EVALUATION_DATASETS_NOT_REGISTERED")
    for dataset in chosen:
        progress("VERIFY_DATASET_PREDICTIONS_BEFORE_GT", dataset=dataset)
        if len(inspect_dataset(regfile, dataset, reg=reg)) != counts[dataset]:
            raise ValueError(f"INCOMPLETE_PREDICTIONS:{dataset}")
    progress("ALL_SELECTED_PREDICTIONS_VERIFIED_BEFORE_GT", images=sum(counts[d] for d in chosen))

    manifest = Path(reg["eval_manifest_path"])
    if sha(manifest) != reg["evaluation_manifest_sha256"]:
        raise ValueError("EVALUATION_MANIFEST_CHANGED")
    rows = load(manifest)
    by_task = {row["task_id"]: row for row in rows}
    if len(by_task) != len(rows) or len(rows) != sum(counts.values()):
        raise ValueError("GT_MANIFEST_COUNT_OR_DUPLICATE")

    ref = import_file("_frozen_module_ablation_metrics", TTA / "evaluate.py")
    gt_reader = import_file("_frozen_module_ablation_gt", TTA / "evaluation_gt.py")
    with lease(out.with_name(out.name + ".lock")):
        if out.exists():
            seal = load(out / "RESULT_IDENTITY.json")
            if (seal["registration_sha256"] != sha(regfile) or seal["datasets"] != list(chosen)
                    or any(sha(out / key) != value for key, value in seal["files"].items())):
                raise ValueError("EXISTING_EVALUATION_CHANGED")
            for row in load(out / "gt_bytes_manifest.json"):
                if sha(row["gt_path"]) != row["gt_sha256"]:
                    raise ValueError("EVALUATION_GT_BYTES_CHANGED")
            return load(out / "summary.json")
        stage = out.with_name(out.name + "_attempt_" + uuid.uuid4().hex)
        stage.mkdir(parents=True)
        return score(regfile, reg, predictions, out, stage, chosen, counts, by_task, ref, gt_reader)


def accuracy(correct, valid):
    return 100 * correct / valid if valid else None


def pixel_row(ground, labels, valid, ref, dataset, task, before, after, correct):
    totals = ref.corrections(ground, labels[before], labels[after], valid)
    count = totals["valid_pixels"]
    preserved = correct[before] - totals["break_count"]
    same_wrong = count - correct[before] - totals["fix"] - totals["neutral"]
    if (correct[after] != correct[before] + totals["net"] or
            min(preserved, same_wrong) < 0 or
            preserved + same_wrong + totals["changed"] != count):
        raise ValueError(f"PIXEL_COUNT_PARTITION_MISMATCH:{task}:{before}:{after}")
    return dict(dataset=dataset, task_id=task, before=before, method=after,
        ignored_pixels=int(ground.size-count), correct_pixels=correct[after],
        incorrect_pixels=count-correct[after], reference_correct_pixels=correct[before],
        unchanged_correct=preserved, unchanged_incorrect=same_wrong,
        pixel_accuracy_pct=accuracy(correct[after], count),
        reference_pixel_accuracy_pct=accuracy(correct[before], count),
        delta_pixel_accuracy_pp=accuracy(totals["net"], count), **totals)


INTEGER_PIXEL_FIELDS = (
    "valid_pixels", "ignored_pixels", "correct_pixels", "incorrect_pixels", "reference_correct_pixels",
    "unchanged_correct", "unchanged_incorrect", "fix", "break_count", "neutral", "net", "changed",
)


def aggregate_pixel(counts):
    total = counts["valid_pixels"]
    return dict(**{field: counts[field] for field in INTEGER_PIXEL_FIELDS},
        pixel_accuracy_pct=accuracy(counts["correct_pixels"], total),
        reference_pixel_accuracy_pct=accuracy(counts["reference_correct_pixels"], total),
        delta_pixel_accuracy_pp=accuracy(counts["net"], total))


def score(regfile, reg, predictions, out, stage, chosen, counts, by_task, ref, gt_reader):
    import csv
    all_matrices, by_dataset, by_class, pairs, gt_manifest = {}, [], [], [], []
    pixel_totals = {arm: Counter() for arm in ARMS}
    image_fields = ("dataset", "task_id", "before", "method", "pixel_accuracy_pct",
                    "reference_pixel_accuracy_pct", "delta_pixel_accuracy_pp", *INTEGER_PIXEL_FIELDS)
    with (stage / "per_image_pixels.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=image_fields)
        writer.writeheader()
        for dataset in chosen:
            names = reg["class_names"][dataset]
            n = len(names)
            matrices = {arm: np.zeros((n, n), dtype=np.int64) for arm in ARMS}
            after_counts = {arm: Counter() for arm in ARMS}
            seconds = 0.0
            for index, row in enumerate(reg["datasets"][dataset]["rows"], 1):
                task = row["task_id"]
                ground = dict(by_task[task])
                if any(row[key] != ground[key] for key in row) or ground["num_classes"] != n or ground["ignore_index"] != 255:
                    raise ValueError(f"GT_RGB_OR_CLASS_PROTOCOL_CHANGED:{task}")
                digest = sha(ground["gt_path"])
                if ground["gt_sha256"] not in (None, digest):
                    raise ValueError(f"GT_BYTES_CHANGED:{task}")
                ground["gt_sha256"] = digest
                gt_manifest.append(ground)
                file = predictions / dataset / (task + ".npz")
                receipt = load(file.with_suffix(".json"))
                if sha(file) != receipt["prediction_file_sha256"]:
                    raise ValueError(f"PREDICTION_CHANGED_DURING_EVALUATION:{task}")
                seconds += receipt["trace"]["total_seconds"]
                gt = gt_reader.load_gt(ground, row["image_hw"], reg["bundle_root"])
                with np.load(file, allow_pickle=False) as arrays:
                    predictions_by_arm = {arm: arrays[arm] for arm in ARMS}
                correct = {}
                for arm, predicted in predictions_by_arm.items():
                    cm, valid = ref.confusion(gt, predicted, n, 255)
                    matrices[arm] += cm
                    correct[arm] = int(cm.trace())
                for before, after in COMPARISONS:
                    values = pixel_row(gt, predictions_by_arm, valid, ref, dataset, task, before, after, correct)
                    writer.writerow(values)
                    after_counts[after].update({key: values[key] for key in INTEGER_PIXEL_FIELDS})
                if index == 1 or index % 100 == 0 or index == counts[dataset]:
                    progress("SENSITIVITY_EVALUATING", dataset=dataset, complete=index, total=counts[dataset])

            base, _, class_mask = ref.metric(matrices["k0"])
            metrics = {}
            metric_rows = {}
            for arm, cm in matrices.items():
                miou, class_iou, present = ref.metric(cm)
                fixed, _, _ = ref.metric(cm, class_mask)
                metrics[arm] = miou, fixed
                all_matrices[f"{dataset}__{arm}"] = cm
                pixels = aggregate_pixel(after_counts[arm])
                if pixels["correct_pixels"] != int(cm.trace()) or pixels["valid_pixels"] != int(cm.sum()):
                    raise ValueError(f"DATASET_PIXEL_TOTALS_DO_NOT_MATCH_CONFUSION:{dataset}:{arm}")
                pixel_totals[arm].update(after_counts[arm])
                metric_rows[arm] = dict(dataset=dataset, method=arm, images=counts[dataset],
                    miou=miou, delta_vs_k0=miou-base, fixed_k0_miou=fixed, fixed_k0_delta=fixed-base,
                    entered_classes=int((present & ~class_mask).sum()), exited_classes=int((class_mask & ~present).sum()),
                    joint_inference_mean_seconds=seconds/counts[dataset], pixel_reference=REFERENCES[arm], **pixels)
                tp, pred, truth = cm.diagonal(), cm.sum(0), cm.sum(1)
                by_class.extend(dict(dataset=dataset, method=arm, class_id=i, class_name=name,
                    iou=float(class_iou[i]*100), k0_union_positive=bool(class_mask[i]), union_positive=bool(present[i]),
                    TP=int(tp[i]), FP=int(pred[i]-tp[i]), FN=int(truth[i]-tp[i]),
                    gt_pixels=int(truth[i]), predicted_pixels=int(pred[i]))
                    for i, name in enumerate(names))
            for before, after in COMPARISONS:
                pairs.append(dict(dataset=dataset, before=before, after=after,
                    delta_miou=metrics[after][0]-metrics[before][0], fixed_k0_delta=metrics[after][1]-metrics[before][1],
                    **aggregate_pixel(after_counts[after])))
                result_row = metric_rows[after]
                result_row["delta_vs_control"] = metrics[after][0] - metrics[before][0]
                result_row["fixed_k0_delta_vs_control"] = metrics[after][1] - metrics[before][1]
            by_dataset.extend(metric_rows.values())

    macro = []
    for arm in ARMS:
        entries = [row for row in by_dataset if row["method"] == arm]
        means = {key: float(np.mean([row[key] for row in entries]))
                 for key in ("miou", "delta_vs_k0", "fixed_k0_miou", "fixed_k0_delta",
                             "delta_vs_control", "fixed_k0_delta_vs_control")}
        pixels = aggregate_pixel(pixel_totals[arm])
        macro.append(dict(method=arm, datasets=len(chosen), images=sum(counts[d] for d in chosen),
            pixel_reference=REFERENCES[arm],
            macro_pixel_accuracy_pct=float(np.mean([row["pixel_accuracy_pct"] for row in entries])),
            macro_delta_pixel_accuracy_pp=float(np.mean([row["delta_pixel_accuracy_pp"] for row in entries])),
            pooled_pixel_accuracy_pct=pixels["pixel_accuracy_pct"],
            pooled_reference_pixel_accuracy_pct=pixels["reference_pixel_accuracy_pct"],
            pooled_delta_pixel_accuracy_pp=pixels["delta_pixel_accuracy_pp"],
            **means, **{field: pixels[field] for field in INTEGER_PIXEL_FIELDS}))
    for name, rows in (("macro", macro), ("per_dataset", by_dataset), ("per_class", by_class), ("pairwise", pairs)):
        ref.write_csv(stage / (name + ".csv"), rows)
    save_npz(stage / "confusions.npz", **all_matrices)
    publish(stage / "gt_bytes_manifest.json", gt_manifest)
    result = dict(status="SPE_K3_SENSITIVITY_COMPLETE", datasets=list(chosen), macro=macro,
                  method_protocol=reg["method"], GT_only_after_prediction_validation=True)
    publish(stage / "summary.json", result)
    publish(stage / "RESULT_IDENTITY.json", dict(registration_sha256=sha(regfile), datasets=list(chosen),
        files={p.name: sha(p) for p in stage.iterdir() if p.is_file()}))
    stage.rename(out)
    return result
