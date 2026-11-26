"""Run the seven sensitivity arms using the deployed SPE K3 context."""
from pathlib import Path
from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch
import argparse,gc,json,os,shutil,time,traceback,uuid
import numpy as np
from full8_common import (ARMS,registration,inspect_dataset,exclusive_lock,canonical,sha,sha_array,publish,save_npz,load)
from gpu_support import configure_frozen_imports
from a10_bootstrap import progress
from worker import FrozenRuntime,validate_job
from checkpoint_io import checkpoint_mmap
from bounded_heads import scoped_bounded_heads
from bounded_segmentation import scoped_bounded_segmentation
from k3_context import build_k3_contexts
from context_cache import freeze_bank
from standalone_init import replacement_only_initialization
from k3_context import use_k3_replacement_context
from sensitivity_context import add_fourth_context, load_sweep_plans
from ablation_runtime import run_image
from tta import labels
from efficiency_postprocess import FrozenFGSTGV
from module_inference import infer_rows
HERE=Path(__file__).resolve().parent

def numerical(a,b,background,limits):
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('NONFINITE_OR_SHAPE_DRIFT')
    e=np.abs(a-b);different=int(np.count_nonzero(labels(a,background)!=labels(b,background)))
    result=dict(max_abs=float(e.max()),mean_abs=float(e.mean()),labels_different=different,pixels=int(a.shape[1]*a.shape[2]),
                continuous_sha_equal=sha_array(a)==sha_array(b))
    if result['max_abs']>limits['max_abs'] or result['mean_abs']>limits['mean_abs'] or different>max(limits['minimum_label_tolerance'],limits['label_difference_fraction']*result['pixels']):raise ValueError('FP16_NUMERICAL_CONTROL_FAILED:'+json.dumps(result))
    return result

def infer(runtime,rgb,bank,cache,plan,bounded=True,exact_check=False):
    """One shared frozen Anchor/Top2/K3 pass; only K3 is submitted to GVRR."""
    torch=runtime.torch;model=runtime.model
    runtime.old.numeric_policy(torch,runtime.paths['wrapper'],runtime.contract['numeric_policy'])
    previous=model.text_encoder.cache;model.text_encoder.cache=dict(cache)
    try:
        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        captured={}
        def capture(name,score):
            values=score.detach().float().cpu().numpy().copy()
            if name=='safe_k3':captured['safe_k3']=values
            return labels(values,runtime.background).astype(np.uint16)
        with ExitStack() as stack:
            if bounded:
                stack.enter_context(scoped_bounded_heads(model,query_chunk=8))
                stack.enter_context(scoped_bounded_segmentation(model,prompt_chunk=4))
            stack.enter_context(use_k3_replacement_context(runtime.generator,bank,plan))
            _,detail=run_image(runtime,rgb,{'safe_k3':plan},analysis=True,exact_check=exact_check,
                               selected_methods={'awm','safe_k3'},score_transform=capture)
        torch.cuda.synchronize()
        s=captured['safe_k3']
        if s.dtype!=np.float32 or s.shape!=(len(runtime.names),rgb.height,rgb.width) or not np.isfinite(s).all() or s.min()<0 or s.max()>1:raise ValueError('AWM_RESPONSE_INVALID')
        trace=dict(AWM_seconds=time.perf_counter()-start,preview_active_classes=detail['active_class_ids'],timing=detail,
            full_image_encoder_calls=1,preview_image_encoder_calls=int(model.tau>0),original_CPE_forwards=0,new_context_enabled=True,
            auxiliary_prompt_count=3,k3_extension=detail['methods']['safe_k3'],
            peak_cuda_allocated_bytes=int(torch.cuda.max_memory_allocated()),peak_cuda_reserved_bytes=int(torch.cuda.max_memory_reserved()))
        return s,trace
    finally:model.text_encoder.cache=previous

def complete(runtime,rgb,bank,cache,plan,chain):
    s,trace=infer(runtime,rgb,bank,cache,plan);torch=runtime.torch
    image=np.asarray(rgb,dtype=np.uint8).copy();start=time.perf_counter()
    refined=chain(image,s);torch.cuda.synchronize()
    trace.update(GVRR_seconds=time.perf_counter()-start,GVRR=chain.last_diagnostics,
        GVRR_source_sha256=chain.source_audit['chain_sha256'],AWM_response_sha256=sha_array(s),refined_response_sha256=sha_array(refined))
    trace['peak_cuda_allocated_bytes']=max(trace['peak_cuda_allocated_bytes'],int(torch.cuda.max_memory_allocated()))
    trace['peak_cuda_reserved_bytes']=max(trace['peak_cuda_reserved_bytes'],int(torch.cuda.max_memory_reserved()))
    y=labels(refined,runtime.background).astype(np.uint16)
    return y,trace

def qualify(runtime,bank,cache,plan,chain,reg,ds,attempt,single):
    rows=reg['smoke_rows'][ds];low=rows['low'];high=low if single else rows['high']
    for row in (low,high):
        if sha(row['rgb_path'])!=row['image_sha256']:raise ValueError('SMOKE_RGB_CHANGED')
    rgb=runtime.model.load_image(low['rgb_path']).convert('RGB')
    a,ta=infer(runtime,rgb,bank,cache,plan,False,True);b,tb=infer(runtime,rgb,bank,cache,plan,True)
    if ta['preview_active_classes']!=tb['preview_active_classes']:raise ValueError('BOUNDED_ADMISSION_CHANGED')
    report=dict(bounded_control=numerical(a,b,runtime.background,reg['passivity_limits']),
        original_CPE_forwards=0,GT_read=False,GVRR_factory_control=chain.verify_reference())
    out=chain(np.asarray(rgb,dtype=np.uint8).copy(),b)
    report['GVRR_same_input_replay']=chain.verify_replay(np.asarray(rgb,dtype=np.uint8).copy(),b,out)
    del a,b,out,rgb;gc.collect();runtime.torch.cuda.empty_cache()
    rgb=runtime.model.load_image(high['rgb_path']).convert('RGB')
    y,trace=complete(runtime,rgb,bank,cache,plan,chain)
    report.update(status='PASS',low_row=low,high_row=high,high_complete_method=trace,prediction_sha256=sha_array(y))
    publish(attempt/'smoke.json',report)
    progress('FULLMETHOD_GPU_SMOKE_PASS',dataset=ds)

def run(regfile,ds,smoke_only=False,single=False,probe_task_id=None):
    regfile=Path(regfile).absolute();output=regfile.parent;reg=registration(regfile)
    if probe_task_id is not None and (not smoke_only or not single):
        raise ValueError('TARGET_PROBE_REQUIRES_SINGLE_GPU_SMOKE')
    with exclusive_lock(output/'leases'/(ds+'.lock')):
        done=inspect_dataset(regfile,ds,reg=reg);rows=reg['datasets'][ds]['rows']
        if len(done)==len(rows) and not smoke_only:progress('SKIP_VERIFIED_DATASET',dataset=ds);return
        attempt=output/'lifecycles'/ds/uuid.uuid4().hex;attempt.mkdir(parents=True)
        try:
            restoration=configure_frozen_imports(reg)
            from activesam import segmentor,prompts
            def forbidden(*a,**k):raise RuntimeError('WORDNET_QUERY_FORBIDDEN_IN_FULL_METHOD')
            job=dict(schema='TTA_FORMAL_DATASET_JOB_V1',mode='native',model_lifetime='dataset',rows=rows,
                paths=reg['runtime_paths'],source_binding=reg['source_binding'],config_identity=sha(regfile))
            validate_job(job);progress('REPLACEMENT_ONLY_MODEL_LOAD_BEGIN',dataset=ds)
            with patch.object(prompts,'wordnet_hypernyms',forbidden):
                with replacement_only_initialization(segmentor):
                    with checkpoint_mmap(reg['runtime_paths']['checkpoint'],reg['source_binding']['assets']['checkpoint']) as mmap:runtime=FrozenRuntime(job)
                if mmap['intercepted_calls']!=1:raise ValueError('EXPECTED_ONE_CHECKPOINT_LOAD')
                progress('MODEL_LOADED',dataset=ds,seconds=runtime.init_seconds)
                cache=dict(runtime.model.text_encoder.cache)
                plan,plan4,plan_sha=load_sweep_plans(runtime)
                base_bank=build_k3_contexts(runtime.model,plan)['complement_relation']
                bank=add_fourth_context(base_bank,plan4)
                for key in ('wordnet_used','original_context_values_read','original_context_masks_read'):
                    if bank.metadata[key]:raise ValueError('NEW_BANK_DEPENDS_ON_OLD_CPE')
                spec=dict(registration_sha256=sha(regfile),dataset=ds,class_of_prompt=runtime.model.class_of_prompt.tolist(),
                          prompt_names=list(runtime.model.prompts),selected_prompts={str(k):list(v) for k,v in plan.items()},
                          k4_prompts={str(k):list(v) for k,v in plan4.items()},
                          k3_prompt_plan_sha256=plan_sha,source_binding=reg['source_binding'])
                bank=freeze_bank(bank,output/'context_banks'/ds,spec,publish,save_npz)
                canonical_bank=replace(bank,auxiliary_rows=base_bank.auxiliary_rows,
                                       selected_prompts=base_bank.selected_prompts)
                del base_bank
                progress('GVRR_FROZEN_CHAIN_LOAD',dataset=ds)
                chain=FrozenFGSTGV(HERE/'efficiency_vendor/fgs_tgv_20261024')
                folder=output/'predictions'/ds
                identity=canonical(dict(registration_sha256=sha(regfile),source_binding=reg['source_binding'],runtime_paths=reg['runtime_paths'],
                    arms=list(ARMS),class_names=runtime.names,numeric_policy=runtime.numeric,actual_model_config=runtime.actual,AWM_frozen=True,ECD=False,inference_GT_read=False,
                    variant_metadata=dict(source_text_sha256=bank.metadata['source_text_sha256']),GVRR_source=chain.source_audit,
                    replacement_only_initialization=True,original_CPE_forwards=0,WordNet_queries=0,
                    k3_prompt_plan_sha256=plan_sha,method='Frozen SPE K3 text inventory; AWM K0-K4 and K3 alpha sensitivity'))
                publish((attempt if smoke_only else folder)/'identity.json',identity)
                publish(attempt/'model_observation.json',dict(init_seconds=runtime.init_seconds,checkpoint_io=mmap,import_policy=restoration,context=bank.metadata,GT_read=False))
                qualify(runtime,canonical_bank,cache,plan,chain,reg,ds,attempt,single)
                if probe_task_id is not None:
                    matches=[row for row in rows if row['task_id']==probe_task_id]
                    if len(matches)!=1:raise ValueError('TARGET_PROBE_NOT_IN_REGISTERED_DATASET')
                    row=matches[0]
                    if sha(row['rgb_path'])!=row['image_sha256']:raise ValueError('TARGET_PROBE_RGB_CHANGED')
                    rgb=runtime.model.load_image(row['rgb_path']).convert('RGB')
                    if [rgb.height,rgb.width]!=row['image_hw']:raise ValueError('TARGET_PROBE_RGB_SIZE_CHANGED')
                    y,trace=complete(runtime,rgb,canonical_bank,cache,plan,chain)
                    publish(attempt/'target_probe.json',dict(status='PASS',row=row,
                            prediction_sha256=sha_array(y),trace=trace,GT_read=False,
                            prediction_not_sealed_as_formal_result=True))
                    progress('TARGET_PROBE_PASS',dataset=ds,task_id=probe_task_id)
                if smoke_only:
                    high = reg['smoke_rows'][ds]['high']
                    rgb = runtime.model.load_image(high['rgb_path']).convert('RGB')
                    predictions, trace = infer_rows(runtime, rgb, bank, cache, plan, chain, scratch=attempt)
                    if set(predictions) != set(ARMS):
                        raise ValueError('ABLATION_SMOKE_MISSING_ROWS')
                    publish(attempt/'ablation_smoke.json',dict(status='PASS',task_id=high['task_id'],
                        prediction_sha256={key:sha_array(value) for key,value in predictions.items()},trace=trace))
                    progress('SENSITIVITY_SEVEN_ROWS_SMOKE_PASS',dataset=ds)
                    return
                identity_sha=sha(folder/'identity.json')
                for i,row in enumerate(rows):
                    if row['task_id'] in done:continue
                    stop=os.environ.get('A10_STOP_FILE')
                    if stop and Path(stop).exists():raise RuntimeError('STOP_REQUESTED_SEALED_PREFIX_PRESERVED')
                    if shutil.disk_usage(output).free<reg['disk']['stop_below_free_bytes']:raise OSError('DISK_LOW_PREFIX_PRESERVED')
                    if sha(row['rgb_path'])!=row['image_sha256']:raise ValueError('RGB_CHANGED')
                    progress('IMAGE_BEGIN',dataset=ds,index=i,task_id=row['task_id'])
                    rgb=runtime.model.load_image(row['rgb_path']).convert('RGB')
                    if [rgb.height,rgb.width]!=row['image_hw']:raise ValueError('RGB_SIZE_CHANGED')
                    predictions,trace=infer_rows(runtime,rgb,bank,cache,plan,chain,scratch=attempt)
                    if set(predictions)!=set(ARMS):raise ValueError('ABLATION_MISSING_ROWS')
                    pred=folder/(row['task_id']+'.npz')
                    save_npz(pred,**predictions)
                    publish(pred.with_suffix('.json'),dict(complete=True,row=row,identity_sha256=identity_sha,prediction_file_sha256=sha(pred),
                        prediction_sha256={key:sha_array(value) for key,value in predictions.items()},
                        trace=trace,lifecycle=str(attempt),GT_USED_IN_INFERENCE=False))
                    progress('SENSITIVITY_IMAGE_SEALED',dataset=ds,complete=len(done)+1,total=len(rows))
                    done.add(row['task_id'])
                    del predictions,trace,rgb
                publish(attempt/'completion.json',dict(complete=True,dataset=ds,images=len(rows),GT_read=False))
        except BaseException as e:
            publish(attempt/'failure.json',dict(error=type(e).__name__,message=str(e),traceback=traceback.format_exc(),no_fallback=True));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',required=True);p.add_argument('--dataset',required=True);p.add_argument('--smoke-only',action='store_true');p.add_argument('--single',action='store_true');p.add_argument('--probe-task-id');a=p.parse_args();run(a.registration,a.dataset,a.smoke_only,a.single,a.probe_task_id)
