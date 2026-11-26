"""One-method cumulative-CM evaluation; no fabricated same-run comparison."""
from pathlib import Path
import importlib.util,json,time,uuid,os
import numpy as np
from full8_common import registration,expected_counts,inspect_dataset,sha,sha_array,load,publish,save_npz,PROJECT,TTA
from a10_bootstrap import progress
HERE=Path(__file__).resolve().parent

def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def evaluate(regfile,predictions,out):
    regfile=Path(regfile).absolute();predictions=Path(predictions).absolute();out=Path(out).absolute()
    r=registration(regfile);counts=expected_counts(r)
    if r['scope_id']=='smoke':raise ValueError('SMOKE_IS_NOT_A_PERFORMANCE_COHORT')
    if predictions!=regfile.parent/'predictions':raise ValueError('UNREGISTERED_PREDICTION_ROOT')
    # Full prediction/source validation barrier BEFORE evaluation manifest or GT bytes.
    for ds,count in counts.items():
        if len(inspect_dataset(regfile,ds,reg=r))!=count:raise ValueError('INCOMPLETE_PREDICTIONS:'+ds)
    progress('ALL_FULL_METHOD_PREDICTIONS_VERIFIED_BEFORE_GT',images=sum(counts.values()))
    ref=imported('_frozen_fullmethod_metrics',TTA/'evaluate.py');gt_reader=imported('_frozen_fullmethod_GT',TTA/'evaluation_gt.py')
    manifest=Path(r['eval_manifest_path'])
    if sha(manifest)!=r['evaluation_manifest_sha256']:raise ValueError('EVALUATION_MANIFEST_CHANGED')
    ev=load(manifest);lookup={(x['dataset'],x['dataset_index']):x for x in ev}
    if len(ev)!=sum(counts.values()) or len(lookup)!=len(ev):raise ValueError('GT_MANIFEST_COUNT_OR_DUPLICATE')
    if out.exists():
        seal=load(out/'RESULT_IDENTITY.json')
        if seal['registration_sha256']!=sha(regfile) or any(sha(out/k)!=v for k,v in seal['files'].items()):raise ValueError('EXISTING_EVALUATION_CHANGED')
        for x in load(out/'gt_bytes_manifest.json'):
            if sha(x['gt_path'])!=x['gt_sha256']:raise ValueError('EVALUATION_GT_BYTES_CHANGED')
        return load(out/'summary.json')
    stage=out.with_name(out.name+'_attempt_'+uuid.uuid4().hex);stage.mkdir(parents=True)
    matrices={};dataset_rows=[];class_rows=[];bound=[]
    baseline=load(HERE/'historical_fullmethod.json');full8=r['scope_id']=='full8'
    for ds,count in counts.items():
        names=r['class_names'][ds];n=len(names);cm=np.zeros((n,n),np.int64);valid_pixels=0
        for i,row in enumerate(r['datasets'][ds]['rows']):
            x=dict(lookup[ds,row['dataset_index']])
            for key in ('task_id','image_sha256','image_hw'):
                if x[key]!=row[key]:raise ValueError('GT_RGB_IDENTITY_MISMATCH:'+key)
            if x['num_classes']!=n or x['ignore_index']!=255:raise ValueError('GT_CLASS_PROTOCOL_CHANGED')
            ghash=sha(x['gt_path'])
            if x.get('gt_sha256') is not None and x['gt_sha256']!=ghash:raise ValueError('GT_BYTES_CHANGED')
            x['gt_sha256']=ghash;bound.append(x)
            p=predictions/ds/(row['task_id']+'.npz');receipt=load(p.with_suffix('.json'))
            if sha(p)!=receipt['prediction_file_sha256']:raise ValueError('PREDICTION_CHANGED_DURING_EVALUATION')
            with np.load(p,allow_pickle=False) as z:y=z['full_method']
            gt=gt_reader.load_gt(x,row['image_hw'],r['bundle_root']);item,valid=ref.confusion(gt,y,n,255);cm+=item;valid_pixels+=int(valid.sum())
            if i%100==0:progress('EVALUATE_FULL_METHOD',dataset=ds,complete=i+1,total=count)
        value,iou,present=ref.metric(cm);matrices[ds+'__full_method']=cm
        dataset_rows.append(dict(dataset=ds,images=count,miou=value,valid_pixels=valid_pixels,
            historical_fullmethod_miou=baseline['per_dataset'][ds] if full8 else None,
            delta_vs_historical_cross_run=value-baseline['per_dataset'][ds] if full8 else None))
        tp=cm.diagonal();pred=cm.sum(0);truth=cm.sum(1)
        for c,name in enumerate(names):class_rows.append(dict(dataset=ds,class_id=c,class_name=name,iou=float(iou[c]*100),union_positive=bool(present[c]),TP=int(tp[c]),FP=int(pred[c]-tp[c]),FN=int(truth[c]-tp[c])))
    macro=float(np.mean([x['miou'] for x in dataset_rows]));ref.write_csv(stage/'per_dataset.csv',dataset_rows);ref.write_csv(stage/'per_class.csv',class_rows)
    macro_row=dict(method='new_context_safe_K3_AWM_GVRR',images=sum(counts.values()),datasets=len(counts),miou=macro,
        historical_fullmethod_miou=baseline['macro8'] if full8 else None,delta_vs_historical_cross_run=macro-baseline['macro8'] if full8 else None)
    ref.write_csv(stage/'macro.csv',[macro_row]);save_npz(stage/'confusions.npz',**matrices);publish(stage/'gt_bytes_manifest.json',bound)
    summary=dict(status='SINGLE_FULLMETHOD_COMPLETE',complete=True,scope=r['scope_id'],macro=macro_row,per_dataset=dataset_rows,
        registration_sha256=sha(regfile),GT_only_after_prediction_validation=True,AWM_frozen=True,ECD=False,GVRR=True,
        comparison='Historical complete-method reference only; different run, NOT same-run paired.',fixed_original_class_set=None,Fix_Break_Neutral=None,
        unavailable_reason='Original method was deliberately not rerun; prior labels/CM are not imported. No invented pairwise metrics.',independent_unseen_test=False)
    publish(stage/'summary.json',summary)
    publish(stage/'RESULT_IDENTITY.json',dict(registration_sha256=sha(regfile),files={p.name:sha(p) for p in stage.iterdir() if p.is_file()}))
    stage.rename(out);return summary
