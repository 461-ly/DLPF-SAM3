"""One persistent frozen dataset model; immutable same-call Native/TTA pairs.

Run through the existing Turing wrapper. No GT path, GT module or evaluation
manifest is accepted. Dense responses remain in memory and are not archived.
"""
from __future__ import annotations
import argparse
import gc
import inspect
import os
from pathlib import Path
import random
import socket
import sys
import time
import traceback
import types
import uuid

import numpy as np
from PIL import Image
from runtime_support import (BACKGROUND,array_sha,code_binding,identity,load,publish,sha,
    save_npz,sealed_worker,validate_row,verified_receipt,verify_source)
from tta import (labels,inverse_flip,select_random_crop,predict_random_crop,
    sliding_windows,SlidingAccumulator)

PATH_KEYS={'bundle_root','checkpoint','wrapper','contract_path','original_source_root',
           'mmcv_compat','windows_image_import_guard','allow_postinit_contract_rebind','historical_crop_method'}

def job_identity(job,row):
    return identity(dict(schema=job['schema'],mode=job['mode'],source_binding=job['source_binding'],
        config_identity=job['config_identity'],row=row,model_lifetime=job['model_lifetime']))

def validate_job(job):
    if set(job)!={'schema','mode','rows','paths','source_binding','config_identity','model_lifetime'}:
        raise ValueError('EXACT_RGB_ONLY_DATASET_JOB_SCHEMA_REQUIRED')
    if job['schema']!='TTA_FORMAL_DATASET_JOB_V1' or job['mode'] not in ('native','random_crop','sliding_smoke'):
        raise ValueError('UNKNOWN_TTA_JOB')
    if set(job['paths'])!=PATH_KEYS:raise ValueError('INFERENCE_PATHS_MUST_EXCLUDE_EVALUATION')
    if not job['rows'] or len({r['dataset'] for r in job['rows']})!=1:raise ValueError('SINGLE_DATASET_JOB_REQUIRED')
    if job['model_lifetime'] not in ('process','dataset','image'):raise ValueError('UNKNOWN_MODEL_LIFETIME')
    if job['model_lifetime']=='process' and len(job['rows'])!=1:
        raise ValueError('HISTORICAL_PROCESS_LIFETIME_REQUIRES_ONE_IMAGE')
    if job['mode']=='sliding_smoke' and len(job['rows'])>8:raise ValueError('SLIDING_FULL8_NOT_AUTHORIZED')
    for row in job['rows']:validate_row(row)
    if len({r['task_id'] for r in job['rows']})!=len(job['rows']):raise ValueError('DUPLICATE_JOB_ROW')

class FrozenRuntime:
    def __init__(self,job):
        self.job=job;self.paths=p=job['paths'];self.dataset=job['rows'][0]['dataset']
        contract,binding=verify_source(p,job['source_binding']);self.contract=contract
        old=sealed_worker(p);self.old=old
        from runtime_support import import_file
        self.original_method=import_file('_tta_sealed_original_method',Path(p['original_source_root'])/'method.py')
        self.original_crop=import_file('_tta_sealed_crop_selector',p['historical_crop_method'])
        socket.socket.connect=old.blocked_network;socket.socket.connect_ex=old.blocked_network
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        import torch
        self.torch=torch
        old.numeric_policy(torch,p['wrapper'],contract['numeric_policy'])
        if not torch.cuda.is_available():raise RuntimeError('REAL_CUDA_REQUIRED')
        torch.manual_seed(71821);np.random.seed(71821);random.seed(71821)
        bundle=Path(p['bundle_root']).resolve(strict=True)
        sys.path[:0]=[str(bundle/'src'),str(bundle),str(bundle/'vendor/activesam_v2')]
        if p['mmcv_compat']:
            from runtime_support import import_file
            import_file('_tta_explicit_mmcv_compat',p['mmcv_compat']).install()
        if p['windows_image_import_guard']:
            if sys.platform!='win32':raise RuntimeError('WINDOWS_GUARD_FORBIDDEN_ON_SERVER')
            guard=types.ModuleType('sam3.model.edt')
            def unavailable(*a,**k):raise RuntimeError('TRACKER_FORBIDDEN_IMAGE_ONLY')
            guard.edt_triton=unavailable;sys.modules[guard.__name__]=guard
        from abcd import model_factory,v2_adapter,fusion
        from abcd.prompt_manifest import load_selected_prompts
        from activesam import segmentor,sam3_utils
        from sam3 import model_builder
        from sam3.model import model_misc,sam3_image,maskformer_segmentation,decoder,sam3_image_processor
        modules=(model_factory,v2_adapter,fusion,segmentor,sam3_utils,model_misc,sam3_image,
                 maskformer_segmentation,decoder,model_builder)
        for module,relative in zip(modules,contract['files']):
            if Path(inspect.getsourcefile(module)).resolve()!=(bundle/relative).resolve():
                raise ValueError('WRONG_FROZEN_IMPORT:'+module.__name__)
        processor='vendor/activesam_v2/sam3/model/sam3_image_processor.py'
        if Path(inspect.getsourcefile(sam3_image_processor)).resolve()!=(bundle/processor).resolve():
            raise ValueError('WRONG_PROCESSOR_ORIGIN')
        # Restore only an explicitly authorized Windows import side effect BEFORE
        # model construction (which may itself calculate frozen text features).
        before_tf32=bool(torch.backends.cuda.matmul.allow_tf32)
        permit=p.get('allow_postinit_contract_rebind') is True
        if permit and sys.platform!='win32':raise RuntimeError('LOCAL_CONTRACT_REBIND_FORBIDDEN_ON_SERVER')
        if permit:
            if contract['numeric_policy']['matmul_allow_tf32'] is not False:
                raise RuntimeError('ONLY_FROZEN_FALSE_MATMUL_CONTRACT_REBIND_ALLOWED')
            torch.backends.cuda.matmul.allow_tf32=False
        prebuild_policy=old.numeric_policy(torch,p['wrapper'],contract['numeric_policy'])
        self.rebind=dict(explicit_local_adapter=permit,matmul_allow_tf32_after_import_before_rebind=before_tf32,
            matmul_allow_tf32_before_model_build=bool(torch.backends.cuda.matmul.allow_tf32),
            numeric_policy_before_model_build=prebuild_policy,
            wrapper_modified=False,dtype_or_attention_changed=False)
        started=time.perf_counter()
        self.model,self.cfg,self.names=model_factory.build_model(bundle,self.dataset,p['checkpoint'])
        torch.cuda.synchronize();self.init_seconds=time.perf_counter()-started
        # Any model-construction change now fails closed; no after-build rescue.
        self.numeric=old.numeric_policy(torch,p['wrapper'],contract['numeric_policy'])
        self.rebind['numeric_policy_after_model_build']=self.numeric
        expected=contract['datasets'][self.dataset];model=self.model;cfg=self.cfg
        if self.names!=expected['class_names'] or sha(cfg.model.vocabulary)!=expected['vocabulary_sha256']:
            raise ValueError('FROZEN_CLASS_ORDER_OR_VOCABULARY_CHANGED')
        actual=dict(resolution=model.processor.resolution,preview_resolution=model.preview_processor.resolution,
            preview_layers=model.preview_layers,preview_queries=model.preview_queries,tau=model.tau,
            bucket_size=model.bucket_size,confidence_threshold=model.confidence_threshold,
            neighbor_tokens=cfg.model.get('neighbor_tokens',2),hypernym_tokens=cfg.model.get('hypernym_tokens',2),
            canonical_names=bool(model.text_encoder.canonical))
        if any(actual[k]!=expected['model_config'][k] for k in actual):raise ValueError('FROZEN_MODEL_CONFIG_CHANGED')
        self.actual=actual;self.background=BACKGROUND.get(self.dataset)
        if model.ecd is not None or model.training or any(x.requires_grad for x in model.parameters()) or model.background_label!=self.background:
            raise ValueError('FROZEN_EVAL_ECD_OFF_BACKGROUND_REQUIRED')
        selected=load_selected_prompts(bundle/'manifests/selected_prompts'/f'{self.dataset}.json',self.names)
        self.generator=v2_adapter.V2ABCDScoreGenerator(model,selected,fasc_enabled=False,background_label=self.background)
        # Persistent reuse must not advance per-image RNG versus a fresh model.
        self.rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state())

    def start_image(self):
        random.setstate(self.rng[0]);np.random.set_state(self.rng[1]);self.torch.set_rng_state(self.rng[2]);self.torch.cuda.set_rng_state(self.rng[3])

    def generate(self,image,name,views,box=None):
        torch=self.torch;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        numeric=self.old.numeric_policy(torch,self.paths['wrapper'],self.contract['numeric_policy'])
        started=time.perf_counter()
        result=self.generator(image,(image.height,image.width))
        torch.cuda.synchronize();seconds=time.perf_counter()-started
        score=result.awm.detach().cpu().numpy().copy()
        if score.dtype!=np.float32 or score.shape!=(len(self.names),image.height,image.width) or not np.isfinite(score).all():
            raise ValueError('INVALID_AWM_CONTINUOUS_RESPONSE')
        if float(score.min())<0 or float(score.max())>1:raise ValueError('AWM_RESPONSE_OUT_OF_FROZEN_RANGE')
        views.append(dict(name=name,bbox=None if box is None else list(box),image_hw=[image.height,image.width],
            seconds=seconds,peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
            peak_reserved_bytes=int(torch.cuda.max_memory_reserved()),runtime=result.runtime,
            active_ids=result.active.detach().cpu().tolist(),numeric_policy_before_forward=numeric,
            score_sha256=array_sha(score),score_dtype=str(score.dtype),
            full_image_encoder_calls=1,preview_image_encoder_calls=1 if self.model.tau>0 else 0))
        del result;return score

def compute_image(runtime,row,mode):
    """All arguments are inference-only. GT cannot affect view selection or labels."""
    if sha(row['rgb_path'])!=row['image_sha256']:raise ValueError('RGB_HASH_CHANGED')
    rgb=runtime.model.load_image(row['rgb_path']).convert('RGB')
    if [rgb.height,rgb.width]!=row['image_hw']:raise ValueError('RGB_SHAPE_CHANGED')
    runtime.start_image();views=[];native=runtime.generate(rgb,'native',views)
    native.setflags(write=False);native_hash=array_sha(native);baseline=labels(native,runtime.background)
    if mode=='native':
        disabled,_=predict_random_crop(native,None,None,None,runtime.background,enabled=False)
        mismatch=int(np.count_nonzero(disabled!=baseline))
        if mismatch or array_sha(native)!=native_hash:raise AssertionError('DISABLED_NATIVE_IDENTITY_FAILED')
        return {'native':baseline},dict(views=views,costs={'native':dict(AWM_calls=1,extra_AWM_calls=0,
            inference_seconds=views[0]['seconds'],peak_allocated_bytes=views[0]['peak_allocated_bytes'])},
            selection=None,random_crop_bbox=None,method_detail={'enabled':False},sliding_detail=None,
            postprocess_seconds=0.0,actual_AWM_calls=1,actual_extra_AWM_calls=0,
            actual_inference_seconds=views[0]['seconds'],disabled_mismatch=0,native_score_sha256=native_hash)
    flip=inverse_flip(runtime.generate(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT),'flip',views))
    flip.setflags(write=False)
    box,selection=select_random_crop(native,flip,runtime.background,row['image_sha256'])
    prior_positions,_=runtime.original_crop.select_positions(native,flip,runtime.background,row['image_sha256'],original=runtime.original_method)
    selection_mismatch=int(box!=prior_positions['random'])
    if selection_mismatch:raise AssertionError('FROZEN_RANDOM_SELECTOR_REPLAY_MISMATCH')
    crop=None if box is None else runtime.generate(rgb.crop(box),'random_crop',views,box)
    if crop is not None:crop.setflags(write=False)
    post=time.perf_counter()
    prediction,detail=predict_random_crop(native,flip,crop,box,runtime.background)
    prior_predictions,_=runtime.original_method.predict_all(native,flip,crop,box,runtime.background)
    replay_mismatch=int(np.count_nonzero(prediction!=prior_predictions['adaptive_crop_mean_control']))
    if replay_mismatch:raise AssertionError('FROZEN_RANDOM_ALGORITHM_REPLAY_MISMATCH')
    disabled,_=predict_random_crop(native,flip,crop,box,runtime.background,enabled=False)
    mismatch=int(np.count_nonzero(disabled!=baseline))
    if mismatch or array_sha(native)!=native_hash:raise AssertionError('DISABLED_EXACT_OR_NATIVE_IMMUTABILITY_FAILED')
    preds={'native':baseline,'random_crop_tta':prediction}
    a_indices=list(range(len(views)));post_seconds=time.perf_counter()-post
    costs={'native':dict(AWM_calls=1,extra_AWM_calls=0,inference_seconds=views[0]['seconds'],
                         peak_allocated_bytes=views[0]['peak_allocated_bytes']),
           'random_crop_tta':dict(AWM_calls=len(a_indices),extra_AWM_calls=len(a_indices)-1,
                inference_seconds=sum(views[i]['seconds'] for i in a_indices),
                peak_allocated_bytes=max(views[i]['peak_allocated_bytes'] for i in a_indices))}
    sliding_detail=None
    if mode=='sliding_smoke':
        windows=sliding_windows(rgb.height,rgb.width);channels=tuple(range(len(runtime.names)))
        accumulator=SlidingAccumulator((rgb.height,rgb.width),len(runtime.names),windows,channels)
        b_indices=[]
        # A's actual random window may be reused by pure sliding; no invented observation.
        for window in windows:
            if crop is not None and tuple(window)==tuple(box):
                score=crop;b_indices.append(a_indices[-1])
            else:
                score=runtime.generate(rgb.crop(window),'sliding_window',views,window);b_indices.append(len(views)-1)
            accumulator.add(window,score,channels)
            if score is not crop:del score
        post=time.perf_counter();sliding,coverage=accumulator.finish()
        preds['sliding_window']=labels(sliding,runtime.background)
        post_seconds+=time.perf_counter()-post
        sliding_detail=dict(boxes=[list(w) for w in windows],global_native_included=False,
            coverage_min=int(coverage.min()),coverage_max=int(coverage.max()),
            grid='unique 75%-corner overlap windows; no flip',continuous_response_fusion=True)
        costs['sliding_window']=dict(AWM_calls=len(windows),extra_AWM_calls=len(windows)-1,
            inference_seconds=sum(views[i]['seconds'] for i in b_indices),
            peak_allocated_bytes=max(views[i]['peak_allocated_bytes'] for i in b_indices),
            costs_scope='pure sliding alone; Native reference and A are shared diagnostic observations')
    return preds,dict(views=views,costs=costs,selection=selection,random_crop_bbox=box,
        method_detail=detail,sliding_detail=sliding_detail,postprocess_seconds=post_seconds,
        actual_AWM_calls=len(views),actual_extra_AWM_calls=len(views)-1,
        actual_inference_seconds=sum(v['seconds'] for v in views),disabled_mismatch=mismatch,
        frozen_algorithm_replay_mismatch=replay_mismatch,historical_crop_selection_replay_mismatch=selection_mismatch,
        native_score_sha256=native_hash)

def run_job(job,output):
    validate_job(job);root=Path(output);root.mkdir(parents=True,exist_ok=True)
    pending=[r for r in job['rows'] if verified_receipt(root,r,job_identity(job,r)) is None]
    if not pending:return dict(status='ALREADY_COMPLETE',images=len(job['rows']))
    runtime=None;completed=0
    for row in pending:
        attempt=root/'images'/row['task_id']/'attempts'/uuid.uuid4().hex
        attempt.mkdir(parents=True,exist_ok=False)
        started=time.perf_counter();jid=job_identity(job,row)
        status=dict(schema='TTA_FORMAL_IMAGE_V1',complete=False,row=row,job_identity=jid,
            config_identity=job['config_identity'],source_identity=job['source_binding'],mode=job['mode'],
            GT_USED_IN_INFERENCE=False,ECD_USED=False,AWM_MODIFIED=False,dense_scores_saved=False,
            model_lifetime=job['model_lifetime'])
        try:
            initialized=runtime is None
            if initialized:runtime=FrozenRuntime(job)
            preds,detail=compute_image(runtime,row,job['mode'])
            save_npz(attempt/'predictions.npz',**{k:y.astype(np.uint16) for k,y in preds.items()})
            status.update(detail,complete=True,class_names=runtime.names,class_count=len(runtime.names),
                image_hw=row['image_hw'],methods=list(preds),actual_model_config=runtime.actual,
                numeric_policy=runtime.numeric,torch=runtime.torch.__version__,cuda=runtime.torch.version.cuda,
                post_initialization_contract_binding=runtime.rebind,
                device=runtime.torch.cuda.get_device_name(0),
                model_initialization_seconds=runtime.init_seconds if initialized else 0,
                predictions_sha256=sha(attempt/'predictions.npz'),end_to_end_seconds=time.perf_counter()-started)
            status['costs']['postprocess_seconds']=status['postprocess_seconds']
            status['costs']['image_wall_seconds']=status['end_to_end_seconds']
            publish(attempt/'run.json',status)
            publish(root/'receipts'/(row['task_id']+'.json'),dict(complete=True,row=row,job_identity=jid,
                run_dir=str(attempt.absolute()),run_json_sha256=sha(attempt/'run.json'),
                predictions_sha256=status['predictions_sha256']))
            completed+=1
            print(f"COMPLETE {row['task_id']} {completed}/{len(pending)} AWM_calls={status['actual_AWM_calls']}",flush=True)
            if job['model_lifetime']=='image':
                del runtime;runtime=None;gc.collect()
        except BaseException as exc:
            status['failure']=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),
                classification='PROTOCOL_OR_ENGINEERING_BLOCKED_NO_NUMERIC_FALLBACK')
            publish(attempt/'run.json',status)
            raise
    return dict(status='DATASET_COMPLETE',completed_now=completed,images=len(job['rows']))

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--job',required=True);ap.add_argument('--output',required=True)
    args=ap.parse_args();run_job(load(args.job),args.output)

if __name__=='__main__':main()
