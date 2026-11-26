from pathlib import Path
import json,os
DATASETS=('voc21','context60','coco_object','voc20','context59','coco_stuff164k','city_scapes','ade20k')
COUNTS=dict(zip(DATASETS,(1449,5105,5000,1449,5105,5000,500,2000)))
def read_settings(path,check_files=True):
    cfg=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    for key in ('python','checkpoint','nltk_data'):
        raw=cfg.get(key,'')
        if not raw or not os.path.isabs(raw):raise ValueError('EXPLICIT_ABSOLUTE_PATH_REQUIRED:'+key)
        cfg[key]=os.path.abspath(raw) # NEVER dereference the Python venv symlink
        if check_files and not Path(raw).exists():raise FileNotFoundError(key+':'+raw)
    if set(cfg.get('data',{}))!=set(DATASETS):raise ValueError('EXACT_EIGHT_DATA_ROOTS_REQUIRED')
    for ds,p in cfg['data'].items():
        if not os.path.isabs(p):raise ValueError('ABSOLUTE_DATA_ROOT:'+ds)
        if check_files and not Path(p).is_dir():raise FileNotFoundError('DATA_ROOT:'+ds+':'+p)
    cfg['gpus']=[str(v) for v in cfg.get('gpus',['0','1'])]
    if not cfg['gpus'] or len(cfg['gpus'])>2 or len(set(cfg['gpus']))!=len(cfg['gpus']):raise ValueError('ONE_OR_TWO_DISTINCT_CONFIGURED_GPUS')
    if int(cfg.get('min_free_mib',20000))<=0:raise ValueError('GPU_FREE_MEMORY_GATE_REQUIRED')
    return cfg
def environment(cfg,gpu=None):
    env=os.environ.copy()
    if not env.get('XDG_CACHE_HOME'):raise RuntimeError('PRIVATE_XDG_CACHE_REQUIRED')
    env.update(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONHASHSEED='71821',
        NLTK_DATA=cfg['nltk_data'],HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',
        OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    if gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(gpu)
    return env
