"""Shared-group/cache execution; actual neural runtime stays in forward_worker."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import importlib.util
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
from threading import Event
import time
import uuid
import numpy as np
from PIL import Image
from registry import spec_path, validate_specs
from source_cache import (COUNTS, array_sha, decision, identity, inside, load, require,
                          sha, source_receipt, verify_content, verify_session)

HERE = Path(__file__).absolute().parent


def publish(path, value):
    value=json.loads(json.dumps(value,allow_nan=False))
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(load(path) == value, 'EXISTING_OUTPUT_DIFFERS:' + str(path)); return
    temp = path.with_name(path.name + '.tmp.' + uuid.uuid4().hex)
    with temp.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.link(temp, path); temp.unlink()  # only this invocation's new temporary link


def save_npz(path, arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp.' + uuid.uuid4().hex)
    with temp.open('xb') as f:
        np.savez_compressed(f, **arrays); f.flush(); os.fsync(f.fileno())
    os.link(temp, path); temp.unlink()


def methods(specs):
    return ('native', *(m for s in specs for m in s['members']))


def group_output(value, members):
    if isinstance(value, np.ndarray) and len(members) == 1:
        value = {members[0]: value}
    require(isinstance(value, dict) and set(value) == set(members), 'GROUP_OUTPUT_MEMBERS_CHANGED')
    return value


def receipt(root, row, eid, names):
    path = Path(root) / 'receipts' / (row['task_id'] + '.json')
    if not path.exists():
        return None
    item = load(path)
    require(item.get('complete') is True and item.get('identity') == eid
            and item.get('row') == row and item.get('methods') == list(names),
            'ROUND2_RECEIPT_IDENTITY_CHANGED')
    attempt = inside(item['attempt'], Path(root) / 'images')
    require(sha(attempt/'predictions.npz') == item['prediction_sha256']
            and sha(attempt/'run.json') == item['run_sha256'], 'ROUND2_RECEIPT_ARTIFACT_CHANGED')
    run = load(attempt/'run.json'); state = load(Path(root)/'EXPERIMENT_IDENTITY.json')
    expected_calls=state.get('AWM_calls_per_image',0); mode=state.get('mode','cache_replay')
    require(run.get('identity') == eid and run.get('row') == row
            and run.get('methods') == list(names) and run.get('complete') is True
            and run.get('AWM_calls') == expected_calls and run.get('source_mode','cache_replay') == mode
            and run.get('GT_used') is False
            and run.get('disabled_mismatch') == 0, 'ROUND2_RUN_PROTOCOL_CHANGED')
    if mode=='new_forward':
        views=run.get('views',[])
        require(expected_calls==1 and len(views)==1 and views[0].get('name')=='native'
                and views[0].get('score_sha256')==run.get('native_score_sha256')
                and run.get('numeric_policy')==state['numeric_policy'], 'NEW_FORWARD_SOURCE_PROTOCOL_CHANGED')
        from response_cache import verify as verify_response_cache
        verify_response_cache(root,row,state,run,attempt)
    groups = {s['group_id']: s['members'] for s in state['specs']}
    require(run.get('group_members') == groups and item.get('group_members') == groups
            and set(run.get('cost', {})) == set(groups)
            and all(run['cost'][g].get('members') == members
                    and run['cost'][g].get('enabled_group_calls') == 1 for g, members in groups.items()),
            'ROUND2_GROUP_MEMBERS_OR_COST_CHANGED')
    return item


def import_factory(spec):
    module_spec = importlib.util.spec_from_file_location('_round2_candidate_' + spec['group_id'], spec_path(spec['module_path']))
    module = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(module)
    return getattr(module, spec['factory'])


def build_operators(specs,device):
    return {s['group_id']:import_factory(s)(s['global_parameters'],device if s['uses_cuda'] else 'cpu') for s in specs}


def predict_groups(scores,rgb,dataset,specs,operators,cuda=None):
    """Same shared-group math for offline cache and fresh Native responses."""
    predictions={'native':decision(scores,dataset)}; costs={}
    for spec in specs:
        group=spec['group_id']; op=operators[group]
        check=group_output(op(rgb,scores,enabled=False),spec['members'])
        require(all(isinstance(v,np.ndarray) and v.shape==scores.shape and v.dtype==np.float32
                    and np.array_equal(v,scores) for v in check.values()),'DISABLED_SCORE_NOT_EXACT:'+group)
        del check
        if spec['uses_cuda']:
            cuda.synchronize(); cuda.reset_peak_memory_stats()
        tick=time.perf_counter()
        refined=group_output(op(rgb,scores,enabled=True),spec['members'])
        if spec['uses_cuda']: cuda.synchronize()
        raw_diagnostics=getattr(op,'last_diagnostics',None)
        diagnostics=None
        if raw_diagnostics is not None:
            try:
                # Deep-copy only JSON metadata. Tensors, arrays and NaN/Inf
                # are rejected rather than retained across image lifetimes.
                diagnostics=json.loads(json.dumps(raw_diagnostics,allow_nan=False))
            except (TypeError,ValueError) as exc:
                raise ValueError('NON_JSON_ALGORITHM_DIAGNOSTICS:'+group) from exc
        for member in spec['members']:
            value=refined[member]
            require(isinstance(value,np.ndarray) and value.shape==scores.shape and value.dtype==np.float32
                    and all(np.isfinite(c).all() and float(c.min())>=0 and float(c.max())<=1 for c in value),
                    'INVALID_REFINED_CONTINUOUS_RESPONSE:'+member)
            predictions[member]=decision(value,dataset)
        costs[group]=dict(postprocess_and_decision_seconds=time.perf_counter()-tick,
                         members=spec['members'],enabled_group_calls=1)
        if diagnostics is not None:
            costs[group]['algorithm_diagnostics']=diagnostics
        if spec['uses_cuda']:
            costs[group].update(GPU_peak_allocated_bytes=int(cuda.max_memory_allocated()),
                                GPU_peak_reserved_bytes=int(cuda.max_memory_reserved()))
        del refined,value
    return predictions,costs


def run_worker(job):
    os.environ['ROUND2_RUN_ROOT']=str(Path(job['output_root']).absolute())
    require(set(job) == {'mode','source_run', 'source_package', 'contract', 'source_session', 'output_root',
            'identity', 'rows', 'specs', 'device'}, 'EXACT_RGB_ONLY_CACHE_JOB_REQUIRED')
    require(job['mode']=='cache_replay','WRONG_CACHE_WORKER_MODE')
    specs = validate_specs(job['specs']); names = methods(specs)
    rows = job['rows']; require(rows and len({r['dataset'] for r in rows}) == 1,
                               'SINGLE_DATASET_WORKER_REQUIRED')
    require(rows == sorted(rows, key=lambda r: r['dataset_index']), 'DATASET_ORDER_CHANGED')
    root = Path(job['output_root']); source = Path(job['source_run'])
    session = load(job['source_session']); contract = load(job['contract'])
    verify_session(session, contract)
    state = load(root/'EXPERIMENT_IDENTITY.json')
    require(state['identity'] == job['identity'] and state['specs'] == list(specs)
            and state['source_identity'] == session['identity'], 'WORKER_SESSION_CHANGED')
    require(sha(job['contract']) == state['contract_sha256'], 'WORKER_CONTRACT_CHANGED')
    require(identity({k: v for k, v in state.items() if k != 'identity'}) == state['identity'],
            'ROUND2_SESSION_HASH_CHANGED')
    # Factories and compiled kernels persist for this dataset, never model calls.
    operators = build_operators(specs,job['device'])
    cuda = None
    if any(s['uses_cuda'] for s in specs):
        import torch
        cuda = torch.cuda
    completed = skipped = 0; started = time.perf_counter()
    for row in rows:
        pointer, attempt, run = source_receipt(source, row, session, contract)
        tick = time.perf_counter(); content = verify_content(row, attempt, run)
        verification_seconds = time.perf_counter()-tick
        old = receipt(root, row, state['identity'], names)
        if old:
            require(old['source_run_sha256'] == pointer['run.json_sha256']
                    and old['source_response_sha256'] == content['response_sha256'],
                    'RESUME_SOURCE_CHANGED')
            skipped += 1; continue
        scores = np.load(attempt/'response.npy', mmap_mode='r', allow_pickle=False)
        rgb = np.asarray(Image.open(row['rgb_path']).convert('RGB')); rgb.setflags(write=False)
        source_sha = array_sha(scores); rgb_sha = array_sha(rgb)
        out = root/'images'/row['task_id']/uuid.uuid4().hex
        out.mkdir(parents=True, exist_ok=False)
        try:
            predictions,costs=predict_groups(scores,rgb,row['dataset'],specs,operators,cuda)
            require(array_sha(scores) == source_sha and array_sha(rgb) == rgb_sha,
                    'IMMUTABLE_SOURCE_MUTATED')
            require(shutil.disk_usage(root).free >= sum(v.nbytes for v in predictions.values()) + 512*1024**2,
                    'ROUND2_PREDICTION_DISK_GUARD')
            save_npz(out/'predictions.npz', predictions)
            report = dict(complete=True, identity=state['identity'], row=row, methods=list(names),
                AWM_calls=0, GT_used=False, disabled_mismatch=0, source_run_sha256=pointer['run.json_sha256'],
                source_mode='cache_replay',
                source_response_sha256=content['response_sha256'], native_array_sha256=array_sha(predictions['native']),
                verification_seconds=verification_seconds, cost=costs, device=job['device'],
                group_members={s['group_id']: s['members'] for s in specs},
                class_names=run['class_names'], source_identity=session['identity'])
            if os.name == 'posix':
                import resource
                report['CPU_process_peak_rss_bytes'] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
            publish(out/'run.json', report)
            publish(root/'receipts'/(row['task_id']+'.json'), dict(complete=True, identity=state['identity'],
                row=row, methods=list(names), attempt=str(out.absolute()),
                group_members={s['group_id']: s['members'] for s in specs},
                source_run_sha256=pointer['run.json_sha256'], source_response_sha256=content['response_sha256'],
                prediction_sha256=sha(out/'predictions.npz'), run_sha256=sha(out/'run.json')))
            completed += 1
        except BaseException as exc:
            publish(out/'failure.json', dict(error_type=type(exc).__name__, error=str(exc),
                                            completed_receipt=False, GT_used=False, AWM_calls=0))
            raise
        del predictions, scores, rgb
    return dict(new_images=completed, skipped_images=skipped, dataset=rows[0]['dataset'],
                wall_seconds=time.perf_counter()-started, AWM_calls=0)


@contextmanager
def controller_lock(root):
    # Fail closed on a stale lock; never delete another controller's lock.
    lock = Path(root)/'.controller_lock'
    try:
        lock.mkdir()
    except FileExistsError:
        raise RuntimeError('ROUND2_CONTROLLER_LOCK_EXISTS: inspect owner before manual recovery') from None
    try:
        yield
    finally:
        lock.rmdir()


def gpu_idle_after_owned_worker(paths, check, parse_inventory, owned_success=False,
                                *, clock=time.monotonic, sleep=time.sleep,
                                query=subprocess.run):
    """Only settle an exited own worker's rolling-util window; never wait for others."""
    require(len(paths['gpus']) == 1, 'SINGLE_ASSIGNED_GPU_CHECK_REQUIRED')
    busy = 'ASSIGNED_GPU_IS_BUSY:' + str(paths['gpus'][0])
    try:
        return check(paths)
    except ValueError as exc:
        if not owned_success or str(exc) != busy:
            raise
    # Initial helper already established no assigned compute process, correct
    # device and sufficient memory. Every retry obtains both inventories anew.
    deadline = clock() + 5.; attempts = 0
    while True:
        remaining = deadline-clock()
        if remaining <= 0:
            raise RuntimeError('OWN_GPU_ROLLING_UTILIZATION_TIMEOUT_5S')
        sleep(min(.5, remaining))
        def read(arguments):
            remaining = deadline-clock()
            if remaining <= 0:
                raise RuntimeError('OWN_GPU_ROLLING_UTILIZATION_TIMEOUT_5S')
            try:
                result = query(['nvidia-smi', *arguments], capture_output=True,
                               text=True, timeout=remaining, check=False)
            except subprocess.TimeoutExpired:
                raise RuntimeError('OWN_GPU_ROLLING_UTILIZATION_TIMEOUT_5S') from None
            if result.returncode:
                raise RuntimeError('NVIDIA_SMI_FAILED:' + result.stderr.strip())
            return result.stdout
        gpu = read(['--query-gpu=index,uuid,name,memory.total,memory.free,memory.used,utilization.gpu',
                    '--format=csv,noheader,nounits'])
        processes = read(['--query-compute-apps=gpu_uuid,pid,process_name,used_memory',
                          '--format=csv,noheader,nounits'])
        attempts += 1
        try:
            result = parse_inventory(gpu, processes, paths['gpus'],
                                     paths['min_total_mib'], paths['min_free_mib'])
        except ValueError as exc:
            # Actual first helper tests processes/device/memory BEFORE util.
            # Any changed safety condition, including another process, stops now.
            if str(exc) != busy:
                raise
            continue
        require(clock() <= deadline, 'OWN_GPU_ROLLING_UTILIZATION_TIMEOUT_5S')
        return dict(result, own_successful_worker_settle_rechecks=attempts,
                    settle_max_seconds=5., other_processes_waited_for=False)


def execute(paths, specs, source_check):
    specs = validate_specs(specs); root = Path(paths['output_root']).absolute()
    mode=source_check.get('mode','cache_replay')
    require(mode in ('cache_replay','new_forward'),'UNKNOWN_SOURCE_MODE')
    if any(s['uses_cuda'] for s in specs):
        require((source_check.get('gpu_postprocess_qualification') or {}).get('status') ==
                'GPU_POSTPROCESS_QUALIFICATION_REPORT_VALID',
                'CONTROLLER_ACTUAL_LINUX_POSTPROCESS_QUALIFICATION_REQUIRED')
    for key in ('source_run', 'source_package', 'bundle'):
        protected = Path(paths[key]).resolve(strict=True)
        require(not root.resolve().is_relative_to(protected)
                and not protected.is_relative_to(root.resolve()), 'ROUND2_OUTPUT_OVERLAPS_SOURCE')
    require(paths.get('gpus') == ['0', '1'], 'CONFIRMED_TWO_DEVICE_DATASET_DISPATCH_REQUIRED')
    root.mkdir(parents=True, exist_ok=True)
    with controller_lock(root):
        payload = dict(schema='ROUND2_SHARED_SOURCE_V1',mode=mode,source_identity=source_check['source_identity'],
            source_run=str(Path(paths['source_run']).absolute()), specs=list(specs),
            RGB_manifest_sha256=source_check['RGB_manifest_sha256'],
            contract_sha256=source_check['contract_sha256'],
            evaluation_manifest_sha256=source_check['evaluation_manifest_sha256'],
            gpu_postprocess_qualification=source_check.get('gpu_postprocess_qualification'),
            model_copresidency_qualification=source_check.get('model_copresidency_qualification'),
            code_sha256={p.name: sha(p) for p in sorted(HERE.glob('*.py'))},
            methods=list(methods(specs)), AWM_calls_per_image=1 if mode=='new_forward' else 0,
            numeric_policy=load(paths['contract'])['numeric_policy'])
        if mode=='new_forward':
            payload['response_cache_plan']=source_check['response_cache_plan']
        payload['identity'] = identity(payload); publish(root/'EXPERIMENT_IDENTITY.json', payload)
        rows = load(Path(paths['source_run'])/'manifests/full8_rgb.json')
        require(dict(Counter(r['dataset'] for r in rows)) == COUNTS, 'FULL8_COHORT_CHANGED')
        tasks = queue.Queue()
        for ds in sorted(COUNTS, key=lambda d: -COUNTS[d]):
            group=[r for r in rows if r['dataset']==ds]
            if mode=='new_forward' and all(receipt(root,r,payload['identity'],methods(specs)) for r in group):
                continue
            tasks.put(group)
        halted = Event(); execution = []
        log = root/'invocations'/uuid.uuid4().hex; log.mkdir(parents=True)
        uses_cuda = mode=='new_forward' or any(s['uses_cuda'] for s in specs)
        gpu_check = gpu_parser = None
        if uses_cuda:
            first = Path(paths['source_package']); sys.path.insert(0, str(first/'runtime_base'))
            try:
                from server_preflight import check_gpu_idle, parse_gpu_inventory
                gpu_check = check_gpu_idle
                gpu_parser = parse_gpu_inventory
            finally:
                sys.path.remove(str(first/'runtime_base'))
        # GPU resource checks reuse the actual first-package helper; no task is stopped.
        def resource_check(gpu, owned_previous_success):
            if not uses_cuda:
                return dict(kind='CPU_ONLY_NO_GPU_INVENTORY_OR_CONTEXT')
            first = Path(paths['source_package'])
            return gpu_idle_after_owned_worker(dict(load(first/'server_paths.json'), gpus=[gpu]),
                gpu_check, gpu_parser, owned_success=owned_previous_success)
        def consumer(gpu):
            local = []; owned_previous_success = False
            while not halted.is_set():
                try:
                    group = tasks.get_nowait()
                except queue.Empty:
                    return local
                ds = group[0]['dataset']
                publish(log/(ds+'_GPU_CHECK.json'), resource_check(gpu, owned_previous_success))
                job = dict(mode=mode,source_run=paths['source_run'], source_package=paths['source_package'], contract=paths['contract'],
                    source_session=str(Path(paths['source_run'])/'EXPERIMENT_IDENTITY.json'),
                    output_root=str(root), identity=payload['identity'], rows=group, specs=list(specs),
                    device='cuda:0' if uses_cuda else 'cpu')
                jp = log/(ds+'_job.json'); publish(jp, job)
                env = os.environ.copy(); env['CUDA_VISIBLE_DEVICES'] = gpu if uses_cuda else ''
                command=[paths['python'],'-B']
                if mode=='new_forward':
                    first=load(Path(paths['source_package'])/'server_paths.json')
                    env.update(NLTK_DATA=first['nltk_data'],CUDA_HOME=first['cuda_home'],
                        HF_HOME=first['hf_home'],TORCH_HOME=first['torch_home'],TMPDIR=first['tmpdir'],
                        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TORCH_CUDA_ARCH_LIST='7.5',
                        PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                        OPENBLAS_NUM_THREADS='4',NUMBA_NUM_THREADS='4')
                    env['PATH']=str(Path(first['cuda_home'])/'bin')+os.pathsep+env.get('PATH','')
                    env['PYTHONPATH']=os.pathsep.join([str(Path(paths['source_package'])/'linux_deps'),
                        *first['pythonpath'],env.get('PYTHONPATH','')])
                    command.append(first['wrapper'])
                command.extend([str(HERE/'run.py'),'--mode',mode,'--worker-job',str(jp),'--authorize-full8'])
                tick = time.perf_counter()
                with (log/(ds+'.log')).open('xb') as stream:
                    result = subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT)
                record = dict(dataset=ds, worker=gpu, returncode=result.returncode,
                              seconds=time.perf_counter()-tick)
                publish(log/(ds+'_result.json'), record); local.append(record)
                if result.returncode:
                    halted.set(); return local
                owned_previous_success = True
            return local
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(consumer, gpu) for gpu in paths['gpus']]
            for future in futures:
                try:
                    execution.extend(future.result())
                except BaseException:
                    halted.set(); raise
        publish(log/'execution.json',dict(datasets=execution,source_mode=mode,
            valid_AWM_calls_per_image=payload['AWM_calls_per_image']))
        require(not halted.is_set() and all(receipt(root, r, payload['identity'], methods(specs))
                for r in rows), 'ROUND2_INCOMPLETE_RESUME_IDENTICAL_COMMAND')
        return summarize(paths, specs, payload, rows)


def metric(cm, fixed=None):
    a = cm.astype(np.float64); tp = a.diagonal(); union = a.sum(0)+a.sum(1)-tp
    present = union > 0; iou = np.divide(tp, union, out=np.zeros_like(tp), where=present)
    mask = present if fixed is None else fixed
    require(bool(mask.any()), 'EMPTY_EVALUATION_CLASS_SET')
    return float(iou[mask].mean()*100), iou, present


def csv_new(path, rows):
    rows = list(rows)
    if rows:
        with Path(path).open('x', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, list(rows[0])); writer.writeheader(); writer.writerows(rows)


def summarize(paths, specs, session, rows, expected_counts=None):
    """All predictions validated before this function imports the GT loader."""
    root = Path(paths['output_root']); names = methods(specs)
    expected_counts = COUNTS if expected_counts is None else expected_counts
    require(dict(Counter(r['dataset'] for r in rows)) == expected_counts, 'EVALUATION_COUNTS_CHANGED')
    pointers = {r['task_id']: receipt(root, r, session['identity'], names) for r in rows}
    require(all(pointers.values()), 'MISSING_PREDICTION_BEFORE_GT')
    ev = load(Path(paths['source_run'])/'manifests/full8_evaluation.json')
    require(sha(Path(paths['source_run'])/'manifests/full8_evaluation.json') ==
            session['evaluation_manifest_sha256'], 'EVALUATION_MANIFEST_CHANGED')
    rgbs = {r['task_id']: r for r in rows}; require(set(rgbs) == {r['task_id'] for r in ev},
                                                 'GT_RGB_ROSTERS_DIFFER')
    base = Path(paths['source_package'])/'runtime_base'; sys.path.insert(0, str(base))
    try:
        spec = importlib.util.spec_from_file_location('_round2_existing_gt', base/'evaluation_gt.py')
        gt_module = importlib.util.module_from_spec(spec); spec.loader.exec_module(gt_module)
    finally:
        sys.path.remove(str(base))
    contract = load(paths['contract']); matrices = {}; sums = {}; image_rows = []; cost_rows = []; method_cost_rows = []; native_cost_rows=[]
    for item in ev:
        row = rgbs[item['task_id']]; pointer = pointers[row['task_id']]
        attempt = Path(pointer['attempt'])
        meta_path = root/'evaluation/checkpoints'/(row['task_id']+'.json')
        if meta_path.exists():
            meta = load(meta_path)
            cp = inside(meta['matrices_path'], root/'evaluation/checkpoint_data')
            require(meta['identity'] == session['identity'] and meta['prediction_sha256'] == pointer['prediction_sha256']
                    and meta['GT_sha256'] == item['gt_sha256'] and sha(item['gt_path']) == item['gt_sha256']
                    and sha(cp) == meta['matrices_sha256'], 'CM_CHECKPOINT_IDENTITY_CHANGED')
            with np.load(cp, allow_pickle=False) as z:
                require(set(z.files) == set(names), 'CM_METHOD_SET_CHANGED')
                cms = {m: z[m].copy() for m in names}
            require(all(cm.shape == (item['num_classes'], item['num_classes']) and cm.dtype.kind in 'iu'
                        and (cm >= 0).all() for cm in cms.values()), 'CM_ENCODING_CHANGED')
            stats = meta['stats']
        else:
            with np.load(attempt/'predictions.npz', allow_pickle=False) as z:
                require(set(z.files) == set(names), 'PREDICTION_METHOD_SET_CHANGED')
                preds = {m: z[m].copy() for m in names}
            gt = gt_module.load_gt(item, row['image_hw'], paths['bundle'])
            valid = gt != item['ignore_index']; c = item['num_classes']; cms = {}; stats = {}
            for m, pred in preds.items():
                require(pred.shape == gt.shape and pred.dtype.kind in 'iu' and pred.min() >= 0
                        and pred.max() < c, 'FINAL_LABEL_ENCODING_CHANGED')
                cms[m] = np.bincount(gt[valid]*c+pred[valid], minlength=c*c).reshape(c, c).astype(np.int64)
                change = valid & (pred != preds['native'])
                fix = int((change & (pred == gt)).sum())
                brk = int((change & (preds['native'] == gt)).sum())
                stats[m] = dict(fix=fix, break_count=brk, neutral=int(change.sum())-fix-brk,
                    changed=int(change.sum()), valid_pixels=int(valid.sum()))
            # Publish the pointer last. Interrupted CM attempts remain separate
            # unreferenced artifacts and do not block a fresh safe attempt.
            cp = root/'evaluation/checkpoint_data'/row['task_id']/uuid.uuid4().hex/'matrices.npz'
            save_npz(cp, cms)
            publish(meta_path, dict(identity=session['identity'], prediction_sha256=pointer['prediction_sha256'],
                GT_sha256=item['gt_sha256'], matrices_path=str(cp.absolute()), matrices_sha256=sha(cp), stats=stats))
        ds = row['dataset']; run = load(attempt/'run.json')
        native_view=run.get('views',[{}])[0]
        native_cost_rows.append(dict(task_id=row['task_id'],dataset=ds,source_mode=run.get('source_mode','cache_replay'),
            AWM_calls=run['AWM_calls'],native_seconds=native_view.get('seconds',0.),
            Native_peak_allocated_bytes=native_view.get('peak_allocated_bytes',0),
            Native_peak_reserved_bytes=native_view.get('peak_reserved_bytes',0),
            model_initialization_seconds=run.get('model_initialization_seconds',0.)))
        native_cost_rows[-1].update(response_cache_status=run.get('response_cache',{}).get('status','SOURCE_REPLAY_NOT_RESAVED'),
            response_cache_bytes=run.get('response_cache',{}).get('bytes',0),
            response_cache_write_seconds=run.get('response_cache',{}).get('seconds',0.))
        lookup = {}; increments={}; ctv_device='not_applicable'
        for group, cost in run['cost'].items():
            diag=cost.get('algorithm_diagnostics') or {}
            increments.update(diag.get('per_method_incremental_seconds',{}))
            ctv_device=diag.get('CTV_original_diagnostics',{}).get('execution_device',ctv_device)
            cost_rows.append(dict(task_id=row['task_id'], dataset=ds, group=group,
                members=','.join(cost['members']), enabled_group_calls=cost['enabled_group_calls'],
                postprocess_seconds=cost['postprocess_and_decision_seconds'], AWM_calls=0))
            for member in cost['members']:
                lookup[member] = (group, cost['postprocess_and_decision_seconds'])
        for m in names:
            matrices.setdefault((ds, m), np.zeros_like(cms[m]))[:] += cms[m]
            total = sums.setdefault((ds, m), {k: 0 for k in stats[m]})
            for key, value in stats[m].items():
                total[key] += value
            image_rows.append(dict(task_id=row['task_id'], dataset=ds, method=m, **stats[m]))
            group, shared = lookup.get(m, ('native', 0.))
            method_cost_rows.append(dict(task_id=row['task_id'], dataset=ds, method=m,
                group=group, shared_group_seconds=shared,
                incremental_stage_seconds=increments.get(m,0.),
                standalone_postprocess_seconds=(increments.get(m,0.)+increments.get('matched_fgs_author_mapped025',0.) if m in ('fgs_mapped025_then_tgv_raw','fgs_mapped025_then_ctv_nuclear_raw') else increments.get(m,0.)),
                CTV_execution_device=ctv_device if 'ctv' in m else 'not_applicable',
                verification_seconds=run['verification_seconds'], AWM_calls=run['AWM_calls'] if m=='native' else 0,
                scope='Lookup only; shared group and verification costs are repeated here, do not sum across methods'))
    output = root/'evaluation'/('summary_'+uuid.uuid4().hex); output.mkdir(parents=True)
    dataset_rows = []; class_rows = []; macro = []
    for ds in expected_counts:
        native, _, fixed = metric(matrices[(ds, 'native')]); native_pred = matrices[(ds, 'native')].sum(0) > 0
        for m in names:
            score, iou, present = metric(matrices[(ds, m)]); fixed_score = metric(matrices[(ds, m)], fixed)[0]
            predicted = matrices[(ds, m)].sum(0) > 0; total = sums[(ds, m)]
            dataset_rows.append(dict(dataset=ds, method=m, images=expected_counts[ds], native_mIoU=native,
                mIoU=score, delta=score-native, fixed_delta=fixed_score-native,
                **total, net=total['fix']-total['break_count'],
                changed_percent=100*total['changed']/total['valid_pixels'],
                evaluation_class_enter=int((present & ~fixed).sum()), evaluation_class_exit=int((fixed & ~present).sum()),
                prediction_class_enter=int((predicted & ~native_pred).sum()), prediction_class_exit=int((native_pred & ~predicted).sum())))
            native_iou = metric(matrices[(ds, 'native')])[1]
            for c, label in enumerate(contract['datasets'][ds]['class_names']):
                cm = matrices[(ds, m)]; base_cm = matrices[(ds, 'native')]
                class_rows.append(dict(dataset=ds, method=m, class_id=c, class_name=label,
                    native_IoU=100*float(native_iou[c]), IoU=100*float(iou[c]), delta=100*float(iou[c]-native_iou[c]),
                    TP_delta=int(cm[c, c]-base_cm[c, c]),
                    FP_delta=int(cm[:, c].sum()-cm[c, c]-base_cm[:, c].sum()+base_cm[c, c]),
                    FN_delta=int(cm[c].sum()-cm[c, c]-base_cm[c].sum()+base_cm[c, c]),
                    native_evaluation_class=bool(fixed[c]), evaluation_class=bool(present[c])))
    for m in names:
        group = [r for r in dataset_rows if r['method'] == m]
        macro.append(dict(method=m, equal_task_mIoU=float(np.mean([r['mIoU'] for r in group])),
            delta=float(np.mean([r['delta'] for r in group])), fixed_delta=float(np.mean([r['fixed_delta'] for r in group])),
            fix=sum(r['fix'] for r in group), break_count=sum(r['break_count'] for r in group),
            neutral=sum(r['neutral'] for r in group), positive_datasets=sum(r['delta'] > 0 for r in group),
            shared_group_seconds=sum(r['shared_group_seconds'] for r in method_cost_rows if r['method'] == m),
            incremental_stage_seconds=sum(r['incremental_stage_seconds'] for r in method_cost_rows if r['method']==m),
            standalone_postprocess_seconds=sum(r['standalone_postprocess_seconds'] for r in method_cost_rows if r['method']==m)))
        if expected_counts == COUNTS:
            macro[-1]['Macro8'] = macro[-1]['equal_task_mIoU']
    for name, values in (('macro', macro), ('per_dataset', dataset_rows), ('per_class', class_rows),
                         ('per_image', image_rows), ('cost', cost_rows), ('cost_per_method', method_cost_rows),
                         ('cost_native',native_cost_rows)):
        csv_new(output/(name+'.csv'), values)
    save_npz(output/'confusion_matrices.npz', {ds+'__'+m: cm for (ds, m), cm in matrices.items()})
    mode=session.get('mode','cache_replay')
    invocations=[load(p) for p in sorted((root/'dataset_invocations').glob('*.json'))]
    require(all(r['identity']==session['identity'] for r in invocations),'MIXED_FORWARD_INVOCATION_IDENTITY')
    actual={key:sum(r.get(key,0) for r in invocations) for key in (
        'AWM_attempted_calls','AWM_completed_calls','AWM_completed_seconds',
        'prefix_replay_calls','prefix_replay_seconds','model_initialization_seconds','worker_wall_seconds')}
    actual['scope']='Recorded worker invocations include failures/replay; killed workers without a final ledger can leave unrecorded work. Worker wall sums are not parallel elapsed wall.'
    report = dict(status=('ROUND2_FRESH_NATIVE_FULL8_PAIRED_COMPLETE' if mode=='new_forward' else 'ROUND2_CACHE_FULL8_PAIRED_COMPLETE') if expected_counts == COUNTS else 'PARTIAL_FIXTURE_PAIRED_COMPLETE', identity=session['identity'],
        images=len(rows),methods=list(names),macro=macro,source_mode=mode,
        valid_paired_AWM_calls=sum(r['AWM_calls'] for r in native_cost_rows),
        actual_recorded_workload=actual,output=str(output),
        equal_task_count=len(expected_counts), formal_Full8=expected_counts == COUNTS,
        total_postprocess_group_seconds=sum(r['postprocess_seconds'] for r in cost_rows),
        response_cache_plan=session.get('response_cache_plan'),
        response_cache_status_counts=dict(Counter(r['response_cache_status'] for r in native_cost_rows)),
        response_cache_saved_bytes=sum(r['response_cache_bytes'] for r in native_cost_rows),
        response_cache_write_seconds=sum(r['response_cache_write_seconds'] for r in native_cost_rows),
        cost_scope='cost.csv and total_postprocess_group_seconds charge each enabled group exactly once. macro shared_group_seconds and cost_per_method.csv are repeated method lookup costs, never additive across group members. Factory setup, verification, disk IO and controller wall time are outside group postprocess_seconds.',
        scope=('New Native and all candidates share each newly generated S; first-run Native labels are never used' if mode=='new_forward' else
               'New candidates and Native from the same original first-run FP16 S')+'; consumed DEV800 overlap is not independent test')
    publish(output/'summary.json', report); return report
