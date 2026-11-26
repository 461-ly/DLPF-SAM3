"""Evaluate sealed labels against the registered GT; reuse frozen metrics."""
from collections import Counter
from pathlib import Path
import uuid

import numpy as np

from a10_bootstrap import progress, lease
from full8_common import ARMS, TOP4, TTA, expected_counts, inspect_dataset, load, publish, registration, save_npz, sha
from runtime_support import import_file


COMPARISONS = (("M0", "M1"), ("M0", "M2"), ("M0", "M3"), ("M0", "M4"),
               ("M2", "M3"), ("M1", "M3"), ("M3", "M4"))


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


def score(regfile, reg, predictions, out, stage, chosen, counts, by_task, ref, gt_reader):
    all_matrices, by_dataset, by_class, pairs, gt_manifest = {}, [], [], [], []
    for dataset in chosen:
        names = reg["class_names"][dataset]
        n = len(names)
        matrices = {arm: np.zeros((n, n), dtype=np.int64) for arm in ARMS}
        corrections = {pair: Counter() for pair in COMPARISONS}
        costs = []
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
            costs.append(receipt["trace"]["total_seconds"])
            gt = gt_reader.load_gt(ground, row["image_hw"], reg["bundle_root"])
            with np.load(file, allow_pickle=False) as arrays:
                labels = {arm: arrays[arm] for arm in ARMS}
            for arm, prediction in labels.items():
                cm, valid = ref.confusion(gt, prediction, n, 255)
                matrices[arm] += cm
            for before, after in COMPARISONS:
                corrections[before, after].update(ref.corrections(gt, labels[before], labels[after], valid))
            if index == 1 or index % 100 == 0 or index == counts[dataset]:
                progress("ABLATION_EVALUATING", dataset=dataset, complete=index, total=counts[dataset])

        base, _, class_mask = ref.metric(matrices["M0"])
        metrics = {}
        for arm, cm in matrices.items():
            miou, class_iou, present = ref.metric(cm)
            fixed, _, _ = ref.metric(cm, class_mask)
            metrics[arm] = (miou, fixed)
            all_matrices[f"{dataset}__{arm}"] = cm
            by_dataset.append(dict(dataset=dataset, method=arm, images=counts[dataset],
                miou=miou, delta_vs_M0=miou - base, fixed_M0_miou=fixed, fixed_M0_delta=fixed - base,
                valid_pixels=int(cm.sum()), entered_classes=int((present & ~class_mask).sum()),
                exited_classes=int((class_mask & ~present).sum()), joint_inference_mean_seconds=float(np.mean(costs))))
            tp = cm.diagonal()
            pred, truth = cm.sum(0), cm.sum(1)
            by_class.extend(dict(dataset=dataset, method=arm, class_id=i, class_name=name,
                iou=float(class_iou[i] * 100), M0_union_positive=bool(class_mask[i]), union_positive=bool(present[i]),
                TP=int(tp[i]), FP=int(pred[i] - tp[i]), FN=int(truth[i] - tp[i]))
                for i, name in enumerate(names))
        for before, after in COMPARISONS:
            pairs.append(dict(dataset=dataset, before=before, after=after,
                delta_miou=metrics[after][0] - metrics[before][0],
                fixed_M0_delta=metrics[after][1] - metrics[before][1],
                **corrections[before, after]))
    macro = []
    for arm in ARMS:
        entries = [row for row in by_dataset if row["method"] == arm]
        means = {key: float(np.mean([row[key] for row in entries]))
                 for key in ("miou", "delta_vs_M0", "fixed_M0_miou", "fixed_M0_delta")}
        macro.append(dict(method=arm, datasets=len(chosen), images=sum(counts[d] for d in chosen), **means))
    for name, rows in (("macro", macro), ("per_dataset", by_dataset), ("per_class", by_class), ("pairwise", pairs)):
        ref.write_csv(stage / (name + ".csv"), rows)
    save_npz(stage / "confusions.npz", **all_matrices)
    publish(stage / "gt_bytes_manifest.json", gt_manifest)
    result = dict(status="SPE_K3_MODULE_ABLATION_COMPLETE", datasets=list(chosen), macro=macro,
                  method_protocol=reg["method"], GT_only_after_prediction_validation=True)
    publish(stage / "summary.json", result)
    publish(stage / "RESULT_IDENTITY.json", dict(registration_sha256=sha(regfile), datasets=list(chosen),
        files={p.name: sha(p) for p in stage.iterdir() if p.is_file()}))
    stage.rename(out)
    return result
