"""Evaluation of immutable, already-completed paired TTA predictions.

This module is never imported by inference. It accumulates confusion matrices
per semantic task, then equally averages the eight task mIoUs. No image-wise
mIoU average is used. Per-image checkpoints permit independent recomputation.
"""
from __future__ import annotations
import argparse
import csv
import io
from pathlib import Path
import time
import numpy as np
from artifact_io import DATASETS, COUNTS, sha, load, identity, publish, new_text
from runtime_support import publish as atomic_publish, save_npz


def confusion(gt, prediction, classes, ignore=255):
    gt, prediction = np.asarray(gt), np.asarray(prediction)
    if gt.shape != prediction.shape or gt.ndim != 2:
        raise ValueError('PREDICTION_GT_GEOMETRY_MISMATCH')
    if not np.issubdtype(prediction.dtype, np.integer) or ((prediction < 0) | (prediction >= classes)).any():
        raise ValueError('PREDICTION_CLASS_ID_INVALID')
    valid = gt != ignore
    if ((gt[valid] < 0) | (gt[valid] >= classes)).any():
        raise ValueError('GT_MAPPING_INVALID')
    return np.bincount(gt[valid].astype(np.int64) * classes + prediction[valid],
                       minlength=classes**2).reshape(classes, classes), valid


def metric(matrix, fixed_mask=None):
    a = np.asarray(matrix, np.float64)
    tp = a.diagonal()
    union = a.sum(0) + a.sum(1) - tp
    present = union > 0
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=present)
    mask = present if fixed_mask is None else np.asarray(fixed_mask, bool)
    if mask.shape != present.shape or not mask.any():
        raise ValueError('EMPTY_OR_INVALID_CLASS_SET')
    return float(iou[mask].mean() * 100), iou, present


def corrections(gt, native, prediction, valid):
    changed = valid & (native != prediction)
    fix = int((changed & (prediction == gt)).sum())
    broken = int((changed & (native == gt)).sum())
    neutral = int(changed.sum()) - fix - broken
    return dict(fix=fix, break_count=broken, neutral=neutral, net=fix-broken,
                changed=fix+broken+neutral, valid_pixels=int(valid.sum()))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, keys)
    writer.writeheader()
    writer.writerows(rows)
    new_text(path, out.getvalue())


def persist_evaluation_checkpoint(item, item_json, cms, stats, item_id):
    """Recover a complete orphan NPZ by recomputing/validating its content.

    Final NPZ and JSON names are published with atomic no-overwrite hard links.
    If interruption leaves NPZ without JSON, the next evaluation has already
    re-read the immutable predictions and GT and recomputed cms; only an exact
    integer-matrix match may acquire new metadata. Corrupt/different files stay
    untouched and raise. A metadata file without its NPZ also fails closed.
    """
    item, item_json = Path(item), Path(item_json)
    if item.is_symlink() or item_json.is_symlink():
        raise ValueError('EVALUATION_CHECKPOINT_SYMLINK_FORBIDDEN')
    if not item.exists():
        if item_json.exists():
            raise ValueError('EVALUATION_CHECKPOINT_MATRIX_MISSING_METADATA_PRESENT')
        try:
            save_npz(item, **cms)
        except FileExistsError:
            # A competing complete publication is never overwritten; validate
            # its actual matrices below. Controller normally prevents writers.
            pass
    try:
        with np.load(item, allow_pickle=False) as stored:
            if set(stored.files) != set(cms):
                raise ValueError('METHOD_SET_MISMATCH')
            for method, expected in cms.items():
                actual = stored[method]
                if (actual.dtype.kind not in 'iu' or actual.shape != expected.shape or
                        np.any(actual < 0) or not np.array_equal(actual, expected)):
                    raise ValueError('MATRIX_CONTENT_MISMATCH')
    except Exception as exc:
        raise ValueError('EVALUATION_CHECKPOINT_INVALID_PRESERVED:' + str(item)) from exc
    metadata = dict(identity=item_id, confusion_sha256=sha(item), counts=stats)
    if item_json.exists():
        if load(item_json) != metadata:
            raise ValueError('EVALUATION_CHECKPOINT_IDENTITY_HASH_OR_COUNTS_MISMATCH')
    else:
        atomic_publish(item_json, metadata)
    return metadata


def method_cost_rows(run, task_id, dataset):
    """Logical method costs from recorded forwards, not joint-run cost division.

    In the B smoke, Native/Flip and a shared Crop may also be observed for A.
    Pure Sliding's own four forwards must not be reported as all six observed
    forwards. These rows overlap and must never be summed across methods.
    Postprocessing and initialization are joint measurements, not attributed.
    """
    rows = []
    for method in run['methods']:
        costs = run['costs'][method]
        calls, extra = int(costs['AWM_calls']), int(costs['extra_AWM_calls'])
        seconds = float(costs['inference_seconds'])
        peak = int(costs['peak_allocated_bytes'])
        if (calls < 1 or extra != calls-1 or not np.isfinite(seconds) or
                seconds < 0 or peak < 0 or calls > len(run['views'])):
            raise ValueError('INVALID_METHOD_COST_RECEIPT:' + method)
        rows.append(dict(task_id=task_id, dataset=dataset, method=method,
            AWM_calls=calls, extra_AWM_calls=extra, inference_seconds=seconds,
            peak_allocated_bytes=peak, model_lifetime=run['model_lifetime'],
            costs_scope=costs.get('costs_scope',
                'logical method forwards; shared observations are not additive across methods')))
    return rows


def summarize_method_costs(rows):
    totals = {}
    for row in rows:
        method = row['method']
        total = totals.setdefault(method, dict(images=0, AWM_calls=0,
            extra_AWM_calls=0, inference_seconds=0., peak_allocated_bytes=0))
        total['images'] += 1
        for key in ('AWM_calls', 'extra_AWM_calls', 'inference_seconds'):
            total[key] += row[key]
        total['peak_allocated_bytes'] = max(total['peak_allocated_bytes'], row['peak_allocated_bytes'])
    native_seconds = totals.get('native', {}).get('inference_seconds', 0.)
    for method, total in totals.items():
        total['inference_ratio_over_paired_native'] = total['inference_seconds']/max(native_seconds, 1e-12)
        total['scope'] = 'logical standalone method forwards measured in shared paired run; do not sum methods'
        total['postprocessing_seconds'] = None
        total['initialization_seconds'] = None
        total['separate_standalone_wall_time_measured'] = False
    return totals


def validate_receipt(pointer_path, evaluation_row, contract, expected_mode):
    pointer = load(pointer_path)
    folder = Path(pointer['run_dir'])
    if not folder.is_absolute():
        folder = Path(pointer_path).parent / folder
    if pointer.get('complete') is not True:
        raise ValueError('INCOMPLETE_INFERENCE_POINTER')
    if sha(folder / 'run.json') != pointer['run_json_sha256']:
        raise ValueError('INFERENCE_RECEIPT_CHANGED')
    run = load(folder / 'run.json')
    if (not run.get('complete') or run.get('mode') != expected_mode
            or run.get('disabled_mismatch') != 0):
        raise ValueError('INVALID_COMPLETION_MODE_OR_DISABLED_RECOVERY')
    row = run['row']
    for key in ('dataset', 'dataset_index', 'image_sha256'):
        if row[key] != evaluation_row[key]:
            raise ValueError(f'UNPAIRED_TASK_IDENTITY: {key}')
    if row != pointer['row'] or run['job_identity'] != pointer['job_identity']:
        raise ValueError('INFERENCE_JOB_POINTER_MISMATCH')
    if run['class_names'] != contract['datasets'][row['dataset']]['class_names']:
        raise ValueError('CLASS_CHANNEL_ORDER_MISMATCH')
    if (run.get('GT_USED_IN_INFERENCE') is not False or run.get('ECD_USED') is not False
            or run.get('AWM_MODIFIED') is not False):
        raise ValueError('INFERENCE_PROTOCOL_FLAGS_MISSING_OR_UNSAFE')
    policies = [run['numeric_policy']] + [v['numeric_policy_before_forward'] for v in run['views']]
    for policy in policies:
        if any(policy.get(k) != v for k, v in contract['numeric_policy'].items()):
            raise ValueError('ACTUAL_FP16_PROTOCOL_MISMATCH')
    predpath = folder / 'predictions.npz'
    if sha(predpath) != pointer['predictions_sha256'] or sha(predpath) != run['predictions_sha256']:
        raise ValueError('PREDICTION_HASH_MISMATCH')
    return run, predpath


def evaluate_receipts(run_root, eval_rows, contract, bundle_root, output_root,
                      expected_counts, expected_mode, dataset_subset=None):
    """run_root directly contains receipts/. output_root must be a new snapshot.

    Missing receipts create a visibly partial snapshot, never a complete Macro8.
    Malformed/present receipts fail closed. Historical outputs are read-only.
    """
    from evaluation_gt import load_gt
    started = time.perf_counter()
    run_root, out = Path(run_root), Path(output_root)
    if out.exists():
        raise FileExistsError(f'NEW_EVALUATION_SNAPSHOT_REQUIRED: {out}')
    datasets = tuple(dataset_subset or DATASETS)
    rows = [r for r in eval_rows if r['dataset'] in datasets]
    keys = [(r['dataset'], r['dataset_index']) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('DUPLICATE_SEMANTIC_TASK')
    out.mkdir(parents=True, exist_ok=False)
    matrices, counts, pair_counts = {}, {d: 0 for d in datasets}, {}
    sources, configs, methods = set(), set(), None
    per_image, runtimes, method_runtimes, used, missing = [], [], [], [], []
    model_lifetimes = set()
    checkpoint_root = run_root / 'evaluation_items'
    for ev in rows:
        dataset, idx = ev['dataset'], int(ev['dataset_index'])
        task_id = f'{dataset}_{idx:06d}'
        pointer = run_root / 'receipts' / (task_id + '.json')
        if not pointer.is_file():
            missing.append(task_id)
            continue
        run, predpath = validate_receipt(pointer, ev, contract, expected_mode)
        names = run['methods']
        if methods is None:
            methods = names
        if names != methods or names[0] != 'native':
            raise ValueError('METHOD_ROSTER_CHANGED_BETWEEN_IMAGES')
        sources.add(identity(run['source_identity']))
        configs.add(run['config_identity'])
        if len(sources) != 1 or len(configs) != 1:
            raise ValueError('MIXED_SOURCE_OR_CONFIG_IN_EVALUATION')
        n = len(run['class_names'])
        # All predictions were written and hashed before this process sees GT.
        with np.load(predpath, allow_pickle=False) as z:
            if set(z.files) != set(methods):
                raise ValueError('PREDICTION_FILE_ROSTER_MISMATCH')
            predictions = {name: np.array(z[name]) for name in methods}
        shape = tuple(run['image_hw'])
        if any(p.shape != shape for p in predictions.values()):
            raise ValueError('PREDICTION_NATIVE_COORDINATES_MISMATCH')
        gt = load_gt(ev, shape, bundle_root)
        cms, stats = {}, {}
        for method in methods:
            cm, valid = confusion(gt, predictions[method], n, int(ev['ignore_index']))
            cms[method] = cm
            matrices.setdefault((dataset, method), np.zeros_like(cm))[:] += cm
            stats[method] = corrections(gt, predictions['native'], predictions[method], valid)
            total = pair_counts.setdefault((dataset, method), {k: 0 for k in stats[method]})
            for k, v in stats[method].items():
                total[k] += v
            per_image.append(dict(task_id=task_id, dataset=dataset, dataset_index=idx,
                image_sha256=ev['image_sha256'], method=method, **stats[method]))
        checkpoint_root.mkdir(exist_ok=True, parents=True)
        item = checkpoint_root / (task_id + '.npz')
        item_json = checkpoint_root / (task_id + '.json')
        item_id = dict(inference_receipt_sha256=sha(pointer), prediction_sha256=sha(predpath),
                       gt_sha256=ev['gt_sha256'], evaluator_sha256=sha(__file__),
                       evaluation_gt_sha256=sha(Path(__file__).with_name('evaluation_gt.py')),
                       row=ev, methods=methods)
        persist_evaluation_checkpoint(item, item_json, cms, stats, item_id)
        counts[dataset] += 1
        used.append(dict(task_id=task_id, receipt_sha256=sha(pointer), run_sha256=sha(predpath.parent/'run.json')))
        costs = run['costs']
        model_lifetimes.add(run['model_lifetime'])
        method_runtimes.extend(method_cost_rows(run, task_id, dataset))
        runtimes.append(dict(task_id=task_id, dataset=dataset,
            model_lifetime=run['model_lifetime'],
            AWM_calls=len(run['views']), native_seconds=float(run['views'][0]['seconds']),
            inference_seconds=sum(float(v['seconds']) for v in run['views']),
            peak_allocated_bytes=max(int(v['peak_allocated_bytes']) for v in run['views']),
            peak_reserved_bytes=max(int(v.get('peak_reserved_bytes', 0)) for v in run['views']),
            postprocess_seconds=float(costs.get('postprocess_seconds', 0)),
            worker_wall_seconds=float(costs.get('image_wall_seconds', 0))))
    if not methods:
        publish(out/'summary.json', dict(status='NO_COMPLETED_IMAGES', complete=False, counts=counts, missing=missing))
        return load(out/'summary.json')
    complete = all(counts.get(d, 0) == int(expected_counts[d]) for d in datasets) and not missing
    all_eight = complete and tuple(datasets) == DATASETS
    dataset_rows, class_rows = [], []
    macro_lists, fixed_lists = {m: [] for m in methods}, {m: [] for m in methods}
    for ds in datasets:
        if not counts[ds]:
            continue
        baseline = matrices[(ds, 'native')]
        native_miou, native_iou, native_mask = metric(baseline)
        for method in methods:
            matrix = matrices[(ds, method)]
            miou, iou, mask = metric(matrix)
            fixed, _, _ = metric(matrix, native_mask)
            macro_lists[method].append(miou)
            fixed_lists[method].append(fixed)
            c = pair_counts[(ds, method)]
            entries = np.flatnonzero(mask & ~native_mask).tolist()
            exits = np.flatnonzero(native_mask & ~mask).tolist()
            dataset_rows.append(dict(dataset=ds, method=method, images=counts[ds], expected_images=expected_counts[ds],
                miou=miou, native_miou=native_miou, delta=miou-native_miou,
                fixed_native_classes_miou=fixed, fixed_delta=fixed-native_miou, **c,
                changed_fraction=c['changed']/max(c['valid_pixels'],1),
                classes_entered=str(entries), classes_exited=str(exits)))
            for ci, name in enumerate(contract['datasets'][ds]['class_names']):
                class_rows.append(dict(dataset=ds, method=method, class_id=ci, class_name=name,
                    native_iou=100*float(native_iou[ci]), iou=100*float(iou[ci]),
                    delta_iou=100*float(iou[ci]-native_iou[ci]),
                    native_in_mean=bool(native_mask[ci]), in_mean=bool(mask[ci]),
                    tp=int(matrix[ci,ci]), native_tp=int(baseline[ci,ci]),
                    fp=int(matrix[:,ci].sum()-matrix[ci,ci]),
                    native_fp=int(baseline[:,ci].sum()-baseline[ci,ci])))
    macro = {m: float(np.mean(macro_lists[m])) for m in methods} if all_eight else None
    fixed_macro = {m: float(np.mean(fixed_lists[m])) for m in methods} if all_eight else None
    total_counts = {m: {k: sum(pair_counts[(d,m)][k] for d in datasets if (d,m) in pair_counts)
                       for k in ('fix','break_count','neutral','net','changed','valid_pixels')} for m in methods}
    cost = dict(AWM_calls=sum(r['AWM_calls'] for r in runtimes),
        inference_seconds=sum(r['inference_seconds'] for r in runtimes),
        native_inference_seconds=sum(r['native_seconds'] for r in runtimes),
        image_worker_wall_seconds_sum=sum(r['worker_wall_seconds'] for r in runtimes),
        peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in runtimes),
        peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in runtimes),
        postprocess_seconds=sum(r['postprocess_seconds'] for r in runtimes))
    cost['extra_AWM_calls'] = cost['AWM_calls']-sum(counts.values())
    cost['inference_ratio_over_paired_native'] = cost['inference_seconds']/max(cost['native_inference_seconds'],1e-12)
    cost['parallel_launch_wall_seconds'] = None  # controller owns actual elapsed wall time
    cost['scope'] = 'all actually observed forwards in the joint run, including diagnostic reference views'
    summary = dict(schema='PAIRED_TTA_CM_V1', status='COMPLETE_PAIRED' if complete else 'PARTIAL_NOT_FINAL',
        complete=complete, all_eight=all_eight, images=sum(counts.values()), counts=counts,
        expected_counts=expected_counts, mode=expected_mode, macro8=macro, fixed_native_macro8=fixed_macro,
        delta_macro8=None if not all_eight else {m: macro[m]-macro['native'] for m in methods},
        fixed_delta_macro8=None if not all_eight else {m: fixed_macro[m]-macro['native'] for m in methods},
        global_counts=total_counts, cost=cost, logical_method_costs=summarize_method_costs(method_runtimes),
        model_lifetimes=sorted(model_lifetimes), disabled_mismatch=0,
        config_identities=sorted(configs), source_identities=sorted(sources), missing=missing,
        evaluation_seconds=time.perf_counter()-started, inference_GT_access=False,
        independent_test=False, includes_consumed_DEV_samples=True,
        formal_full8=all_eight and dict(expected_counts)==COUNTS,
        full8_target_met=None if not(all_eight and dict(expected_counts)==COUNTS) else
            macro['random_crop_tta']-macro['native'] >= .5,
        TTA_is_second_innovation=False, reference_65_452189_used_as_baseline=False,
        input_identity=identity(used), evaluator_sha256=sha(__file__))
    with (out/'confusion_matrices.npz').open('xb') as f:
        np.savez_compressed(f, **{d+'__'+m:cm for (d,m),cm in matrices.items()})
    write_csv(out/'per_dataset.csv',dataset_rows)
    write_csv(out/'per_class.csv',class_rows)
    write_csv(out/'per_image.csv',per_image)
    write_csv(out/'runtime.csv',runtimes)
    write_csv(out/'method_runtime.csv',method_runtimes)
    if all_eight:
        write_csv(out/'macro.csv',[dict(method=m,macro8=macro[m],delta=macro[m]-macro['native'],
            fixed_native_macro8=fixed_macro[m],fixed_delta=fixed_macro[m]-macro['native'],**total_counts[m]) for m in methods])
    publish(out/'input_identity.json',dict(rows=used, evaluation_rows_sha256=identity(rows),contract_sha256=identity(contract)))
    publish(out/'summary.json',summary)
    lines=['# Paired frozen-AWM TTA evaluation','',f"Status: {summary['status']}; images={summary['images']}",
        '', 'Full8/DEV metrics are dataset cumulative-CM mIoUs followed by equal-task averaging.',
        'TTA is an established inference technique; these gains are not a second-module contribution.', '',
        '| Dataset | Method | Native | TTA | Delta | Fixed-class delta | Fix | Break |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in dataset_rows:
        if r['method'] != 'native':
            lines.append(f"| {r['dataset']} | {r['method']} | {r['native_miou']:.6f} | {r['miou']:.6f} | {r['delta']:+.6f} | {r['fixed_delta']:+.6f} | {r['fix']} | {r['break_count']} |")
    lines += ['',f'Macro8: {macro}',f'Fixed Native-class Macro8: {fixed_macro}',
              'Partial snapshots do not supply a formal Macro8.',
              'Full8 contains previously consumed DEV images and is not wholly independent.', '']
    new_text(out/'PAPER_TTA_TABLE.md','\n'.join(lines))
    return summary


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--run-root',required=True);p.add_argument('--evaluation-manifest',required=True)
    p.add_argument('--contract',required=True);p.add_argument('--bundle-root',required=True)
    p.add_argument('--output',required=True);p.add_argument('--expected-counts',required=True)
    p.add_argument('--mode',choices=('random_crop','sliding_smoke'),required=True)
    a=p.parse_args()
    result=evaluate_receipts(a.run_root,load(a.evaluation_manifest),load(a.contract),a.bundle_root,
        a.output,load(a.expected_counts),a.mode)
    print({k:result.get(k) for k in ('status','images','macro8','delta_macro8')})


if __name__=='__main__':
    main()
