from a10_bootstrap import ensure_cache,enable_stack_diagnostics,progress,publish
ensure_cache();enable_stack_diagnostics()
from pathlib import Path
import argparse,copy,importlib,importlib.util,json,os,platform,shutil,sys,time
from settings import read_settings,DATASETS,COUNTS
HERE=Path(__file__).resolve().parent

def preflight(cfg,out):
    progress('PACKAGE_HASH_CHECK')
    from full8_common import verify_package,sha
    lock=verify_package();report=dict(status='LIGHT_CPU_PREFLIGHT',python_literal=cfg['python'],
        sys_executable=sys.executable,sys_prefix=sys.prefix,base_prefix=sys.base_prefix,
        XDG_CACHE_HOME=os.environ['XDG_CACHE_HOME'],modules={},checkpoint='EXISTS_NOT_HASHED_HERE',
        GPU_model='NOT_QUERIED',GPU_capacity='NOT_QUERIED',GPU_smoke='NOT_RUN',native_mmcv_cuda_ops='NOT_RUN')
    expected=cfg.get('expected_module_versions',{'torch':'2.8.0+cu128'})
    if '.'.join(platform.python_version_tuple()[:2])!=cfg.get('expected_python_major_minor','3.12'):raise RuntimeError('SERVER_PYTHON_MAJOR_MINOR_DIFFERS:'+platform.python_version())
    failures=[]
    for name in ('numpy','PIL','yaml','torch','torchvision','mmengine','mmcv','mmseg','yapf','platformdirs','nltk','einops','timm','regex','ftfy','huggingface_hub','iopath'):
        progress('CPU_MODULE_IMPORT',module=name)
        try:
            module=importlib.import_module(name);version=str(getattr(module,'__version__','unknown'))
            report['modules'][name]=dict(status='PASS',version=version)
            if name in expected and version!=expected[name]:raise RuntimeError('SERVER_VERSION_DIFFERS:'+name+':'+version)
        except Exception as e:
            failures.append(name);report['modules'][name]=dict(status='FAIL',error=type(e).__name__+':'+str(e))
    report_path=out/('preflight_'+str(time.time_ns())+'.json')
    if failures:
        report['status']='CPU_IMPORT_PREFLIGHT_FAILED';publish(report_path,report);raise RuntimeError('DEPENDENCY_PREFLIGHT_FAILED:'+str(failures))
    from efficiency_postprocess import audit_chain
    report['GVRR']=audit_chain(HERE/'efficiency_vendor/fgs_tgv_20261024',require_runtime_dependencies=True)
    import torch
    if torch.version.cuda!='12.8':raise RuntimeError('TORCH_CUDA_BUILD_DIFFERS')
    report.update(torch_cuda_build=torch.version.cuda,cuda_masked_for_cpu_probe=True,
        checkpoint_sha_required='9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e',
        checkpoint_validation='MANDATORY_IN_PREPARE_AND_WORKER_NOT_PATH_EXISTS_ONLY',
        package_files=len(lock['files']),status='CPU_IMPORT_PREFLIGHT_PASS_ASSETS_NOT_YET_ACCEPTED')
    publish(report_path,report)
    progress('CPU_PREFLIGHT_COMPLETE',report=str(report_path))

def frozen_loader(paths,ds,root,allow_shim):
    from runtime_support import import_file
    import mmcv
    native=importlib.util.find_spec('mmcv._ext') is not None
    if not native and not allow_shim:raise RuntimeError('NATIVE_MMCV_ABSENT_SHIM_NOT_AUTHORIZED')
    if native:
        import mmcv.ops
    import_file('_a10_prepare_frozen_mmcv',paths['mmcv_compat']).install()
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    import mmseg.datasets
    from mmseg.registry import DATASETS as registry
    vendor=Path(paths['bundle_root'])/'vendor/activesam_v2'
    init_default_scope('mmseg')
    module_name='_a10_original_dataset_loaders'
    dataset_source=vendor/'activesam/datasets.py'
    module=sys.modules.get(module_name)
    if module is None:
        module=import_file(module_name,dataset_source)
    if Path(module.__file__).resolve()!=dataset_source.resolve():
        raise ValueError('REGISTERED_DATASET_MODULE_SOURCE_CHANGED')
    for class_name in ('PascalVOC20Dataset','PascalContext60Dataset','PascalContext59Dataset','COCOObjectDataset'):
        expected_class=getattr(module,class_name,None)
        if expected_class is None or registry.module_dict.get(class_name) is not expected_class:
            raise ValueError('REGISTERED_DATASET_CLASS_IDENTITY_CHANGED:'+class_name)
    cfg=copy.deepcopy(Config.fromfile(vendor/'configs'/('cfg_'+ds+'.py')).test_dataloader.dataset)
    cfg['data_root']=root;return registry.build(cfg)

def prepare(cfg,out,scope,datasets,authorized):
    from full8_common import verify_package,runtime_paths,verify_source,sha,identity,ARMS,canonical,registration,TOP4,SCHEMA,FOUR_DATASET_SCOPES
    if scope=='full8' and not authorized:raise RuntimeError('EXPLICIT_FULL8_AUTHORIZATION_REQUIRED')
    subset = FOUR_DATASET_SCOPES.get(scope)
    chosen = datasets or list(subset or (TOP4 if scope == 'smoke' else DATASETS))
    if not set(chosen).issubset(DATASETS) or len(set(chosen))!=len(chosen):raise ValueError('UNKNOWN_OR_DUPLICATE_TASK')
    if scope in ('dev800','full8') and set(chosen)!=set(DATASETS):raise ValueError('DEV800_FULL8_REQUIRE_ALL_EIGHT_TASKS')
    if subset is not None and set(chosen) != set(subset):
        raise ValueError(f'{scope.upper()}_REQUIRES_FROZEN_FOUR_TASKS')
    full_dataset = scope == 'full8' or subset is not None
    progress('FROZEN_PACKAGE_VALIDATION');lock=verify_package()
    paths=runtime_paths(cfg['checkpoint'])
    progress('CHECKPOINT_AND_SOURCE_HASH_BEGIN',checkpoint=cfg['checkpoint'])
    contract,binding=verify_source(paths) # full weight SHA; no existence-only acceptance
    progress('CHECKPOINT_AND_SOURCE_HASH_PASS',sha256=binding['assets']['checkpoint'])
    import nltk
    nltk.data.path[:]=[cfg['nltk_data']]
    expected=None # Standalone replacement never queries WordNet.
    inputs=canonical(dict(scope_id=scope,tasks=chosen,execution_settings=cfg,package_lock_sha256=sha(HERE/'PACKAGE_SHA256.json'),source_binding=binding))
    regfile=out/'registration.json'
    if regfile.exists():
        r=registration(regfile)
        if r['prepare_inputs']!=inputs:raise ValueError('RESUME_PREPARE_IDENTITY_CHANGED')
        progress('EXISTING_REGISTRATION_VERIFIED');return
    out.mkdir(parents=True,exist_ok=True);publish(out/'prepare_inputs.json',inputs)
    portable=json.loads((HERE/'dev800_identity_roster.json').read_text())
    groups={};evaluation=[];smoke_rows={};loader_audit={}
    from PIL import Image
    for ds in chosen:
        stop=os.environ.get('A10_STOP_FILE')
        if stop and Path(stop).exists():raise RuntimeError('STOP_REQUESTED_PREPARE_PREFIX_PRESERVED')
        chunk=out/'prepared_chunks'/(ds+'.json')
        if chunk.exists():
            saved=json.loads(chunk.read_text())
            if saved['inputs_sha256']!=identity(inputs):raise ValueError('PREPARED_CHUNK_IDENTITY_CHANGED')
        else:
            progress('FROZEN_DATASET_LOADER_BEGIN',dataset=ds,root=cfg['data'][ds])
            loader=frozen_loader(paths,ds,cfg['data'][ds],cfg.get('allow_frozen_mmcv_import_shim',False))
            if len(loader)!=COUNTS[ds] or len(loader.metainfo['classes'])!=len(contract['datasets'][ds]['class_names']):raise ValueError('DATASET_COUNT_OR_CLASSES:'+ds)
            seeds=[x for x in portable if x['dataset']==ds]
            if len(seeds)!=100:raise ValueError('FROZEN_DEV_ROSTER_COUNT')
            if scope=='smoke':
                low=min(seeds,key=lambda x:(x['image_hw'][0]*x['image_hw'][1],x['image_sha256']))
                high=max(seeds,key=lambda x:(x['image_hw'][0]*x['image_hw'][1],x['image_sha256']))
                seeds=list({x['dataset_index']:x for x in (low,high)}.values())
            requested = dict.fromkeys(range(len(loader))) if full_dataset else {x['dataset_index']: x for x in seeds}
            rows=[];ev=[]
            for count,index in enumerate(sorted(requested)):
                if stop and Path(stop).exists():raise RuntimeError('STOP_REQUESTED_PREPARE_PREFIX_PRESERVED')
                progress('RGB_IDENTITY_CHECK',dataset=ds,index=index,completed=count,total=len(requested))
                item=loader.get_data_info(index);rgb=Path(item['img_path']).absolute();gt=Path(item['seg_map_path']).absolute()
                if not rgb.is_file() or not gt.is_file():raise FileNotFoundError(str(rgb)+' OR '+str(gt))
                digest=sha(rgb)
                with Image.open(rgb) as image:hw=[image.height,image.width];image.verify()
                reduce=bool(item.get('reduce_zero_label',loader.reduce_zero_label));n=len(contract['datasets'][ds]['class_names'])
                if item.get('label_map') not in (None,{}) or loader.ignore_index!=255 or (ds=='voc20' and not reduce):raise ValueError('FROZEN_GT_PROTOCOL_CHANGED:'+ds)
                prior=requested[index]
                if prior and (digest!=prior['image_sha256'] or hw!=prior['image_hw'] or reduce!=prior['reduce_zero_label'] or n!=prior['num_classes']):raise ValueError('DEV800_RGB_INDEX_OR_PROTOCOL_MISMATCH:'+ds+':'+str(index))
                row=dict(dataset=ds,dataset_index=index,task_id=f'{ds}_{index:06d}',rgb_path=str(rgb),image_sha256=digest,image_hw=hw)
                rows.append(row);ev.append(dict(**row,gt_path=str(gt),gt_sha256=prior['gt_sha256'] if prior else None,num_classes=n,ignore_index=255,reduce_zero_label=reduce,label_map=None))
            saved=dict(inputs_sha256=identity(inputs),rows=rows,evaluation=ev,
                loader_classes=list(loader.metainfo['classes']),loader_count=len(loader))
            publish(chunk,saved)
        rows=saved['rows'];groups[ds]=dict(rows=rows);evaluation+=saved['evaluation']
        loader_audit[ds]=dict(loader_count=saved['loader_count'],loader_classes=saved['loader_classes'])
        smoke_rows[ds]=dict(low=min(rows,key=lambda x:(x['image_hw'][0]*x['image_hw'][1],x['image_sha256'])),high=max(rows,key=lambda x:(x['image_hw'][0]*x['image_hw'][1],x['image_sha256'])))
        progress('TASK_MANIFEST_COMPLETE',dataset=ds,images=len(rows))
    import torch
    if torch.cuda.is_initialized():raise RuntimeError('CPU_PREPARE_ALLOCATED_CUDA')
    evpath=out/'manifests/evaluation.json';publish(evpath,evaluation)
    r=dict(schema=SCHEMA,arms=list(ARMS),scope_id=scope,formal_full8=scope=='full8',full8_explicitly_authorized=bool(authorized and scope=='full8'),
        independent_validation=False,prepare_inputs=inputs,datasets=groups,runtime_paths=paths,source_binding=binding,bundle_root=paths['bundle_root'],execution_settings=cfg,
        class_names={ds:contract['datasets'][ds]['class_names'] for ds in groups},source_files={str(HERE/name):digest for name,digest in lock['files'].items()},
        package_lock_sha256=sha(HERE/'PACKAGE_SHA256.json'),eval_manifest_path=str(evpath),evaluation_manifest_sha256=sha(evpath),wordnet_zip_sha256=expected,
        selected_using_gt=False,selected_using_prediction_quality=False,inference_GT_access=False,AWM_frozen=True,ECD=False,
        method=json.loads((HERE/'frozen_method.json').read_text()),loader_audit=loader_audit,smoke_rows=smoke_rows,
        passivity_limits=dict(max_abs=.02,mean_abs=.0005,minimum_label_tolerance=4,label_difference_fraction=.001),
        disk=dict(uncompressed_prediction_bytes=len(ARMS)*sum(x['image_hw'][0]*x['image_hw'][1]*2 for g in groups.values() for x in g['rows']),responses_saved=False,stop_below_free_bytes=2**30),
        initialization_protocol='Empty base context with opt-in SPE; shared frozen SAM3 weights; raw full-decode M0; frozen fast paths for M1-M4.',
        memory_policy=dict(query_chunk=8,prompt_chunk=4,trunk_offload=False,resolution_and_precision_unchanged=True))
    publish(regfile,canonical(r));progress('REGISTRATION_COMPLETE',scope=scope,images=sum(len(g['rows']) for g in groups.values()))

def status(out,deep=False):
    from full8_common import registration,expected_counts,inspect_dataset
    r=registration(out/'registration.json',sources=deep)
    print('Scope',r['scope_id'],'(not all scopes are Full8)')
    total=0
    for ds,n in expected_counts(r).items():
        folder=out/'predictions'/ds
        if deep:count=len(inspect_dataset(out/'registration.json',ds,reg=r))
        else:
            allowed={x['task_id']+'.json' for x in r['datasets'][ds]['rows']}
            count=sum(p.name in allowed for p in folder.glob(ds+'_*.json'))
        total+=count;print(f'{ds:18s} {count}/{n}')
    print('TOTAL',total,'/',sum(expected_counts(r).values()),'deep verified' if deep else 'atomic receipt filename count; use --deep for identity/hash validation')

def main():
    p=argparse.ArgumentParser();p.add_argument('command');p.add_argument('--paths',required=True);p.add_argument('--output',required=True);p.add_argument('--scope',default='smoke');p.add_argument('--datasets',nargs='+');p.add_argument('--deep',action='store_true');p.add_argument('--authorize-full8',action='store_true');a=p.parse_args()
    cfg=read_settings(a.paths);os.environ['NLTK_DATA']=cfg['nltk_data'];out=Path(a.output).absolute()
    if a.command=='preflight':preflight(cfg,out)
    elif a.command=='prepare':prepare(cfg,out,a.scope,a.datasets,a.authorize_full8)
    elif a.command=='status':status(out,a.deep)
    elif a.command=='evaluate':
        from fullmethod_evaluate import evaluate
        destination = 'evaluation_top4' if a.datasets and a.scope == 'full8' else 'evaluation'
        result=evaluate(out/'registration.json',out/'predictions',out/destination,a.datasets)
        print(json.dumps(result['macro']))
    else:raise ValueError('UNKNOWN_CPU_STAGE')
if __name__=='__main__':main()
