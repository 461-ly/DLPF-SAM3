from a10_bootstrap import ensure_cache,enable_stack_diagnostics,progress,publish,lease,control_root,diagnostics
ensure_cache();enable_stack_diagnostics()
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from queue import Queue,Empty
from threading import Event
import argparse,json,os,subprocess,time,uuid
from settings import read_settings,environment
from supervision import register_child
HERE=Path(__file__).resolve().parent

def inventory(cfg,gpus):
    r=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu,driver_version','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=30,check=True)
    devices={}
    for line in r.stdout.splitlines():
        i,u,n,total,free,util,driver=[x.strip() for x in line.split(',')]
        devices[i]=dict(uuid=u,name=n,total_mib=int(total),free_mib=int(free),utilization=int(util),driver=driver)
    for g in gpus:
        if g not in devices or devices[g]['free_mib']<cfg.get('min_free_mib',20000):raise RuntimeError('GPU_NOT_PRESENT_OR_FREE_MEMORY_BELOW_CONFIGURED_GATE:'+g+':'+str(devices.get(g)))
    return {g:devices[g] for g in gpus}

def child(cfg,gpu_info,script,args,out,label,wrapper=None):
    invocation=uuid.uuid4().hex
    scratch=Path(os.environ['XDG_CACHE_HOME'])/'workers'/invocation;scratch.mkdir(parents=True)
    env=environment(cfg,gpu_info['uuid']);env['XDG_CACHE_HOME']=str(scratch/'cache')
    Path(env['XDG_CACHE_HOME']).mkdir()
    for k,v in [('TRITON_CACHE_DIR','triton'),('TORCH_EXTENSIONS_DIR','torch_extensions'),('CUDA_CACHE_PATH','cuda')]:env[k]=str(Path(env['XDG_CACHE_HOME'])/v)
    pf=control_root(out)/'worker_progress'/(invocation+'.json');pf.parent.mkdir(parents=True,exist_ok=True)
    pf.write_text(json.dumps(dict(stage='SPAWNING',time=time.time())))
    env.update(A10_PROGRESS_FILE=str(pf),A10_OUTPUT_ROOT=str(out))
    command=[cfg['python'],'-B',str(HERE/'entry.py'),'--script',str(HERE/script)]
    if wrapper:command+=['--wrapper',str(wrapper)]
    command+=args;log=scratch/(label+'.log')
    progress('WORKER_SPAWN',label=label,gpu=gpu_info,temporary_log=str(log))
    with log.open('xb') as f:
        proc=subprocess.Popen(command,env=env,stdout=f,stderr=subprocess.STDOUT)
        record=register_child(out,proc.pid,command,log,pf);last_stamp=None
        while proc.poll() is None:
            try:state=json.loads(pf.read_text())
            except (OSError,ValueError):state=dict(stage='UNKNOWN',time=time.time())
            if state.get('time')!=last_stamp:
                progress('WORKER_PROGRESS',label=label,worker=state);last_stamp=state.get('time')
            if time.time()-state['time']>cfg.get('worker_idle_seconds',1200):
                stop=os.environ.get('A10_STOP_FILE')
                if stop:publish(stop,dict(reason='WORKER_STALLED',pid=proc.pid,time=time.time()))
                raise RuntimeError('WORKER_NO_PROGRESS_NO_RETRY_CHILD_NOT_KILLED:'+json.dumps(dict(record=record,process=diagnostics(proc.pid))))
            time.sleep(2)
    durable=out/'worker_logs'/invocation;durable.mkdir(parents=True,exist_ok=False)
    (durable/log.name).write_bytes(log.read_bytes());publish(durable/'exit.json',dict(returncode=proc.returncode,child=record,gpu=gpu_info))
    if proc.returncode:
        print('\n'.join(log.read_text(errors='replace').splitlines()[-25:]),flush=True)
        raise RuntimeError('GPU_CHILD_FAILED:'+label+':'+str(proc.returncode))
    progress('WORKER_EXIT_PASS',label=label,log=str(durable/log.name))

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('smoke-single','smoke','run'));p.add_argument('--paths',required=True);p.add_argument('--output',required=True);p.add_argument('--scope',default='smoke');p.add_argument('--datasets',nargs='+');p.add_argument('--gpu');p.add_argument('--probe-task-id');p.add_argument('--authorize-full8',action='store_true');p.add_argument('--authorize-gpu-smoke',action='store_true');p.add_argument('--authorize-inference',action='store_true');a=p.parse_args()
    if a.probe_task_id and (a.command!='smoke-single' or not a.datasets or len(a.datasets)!=1):raise ValueError('TARGET_PROBE_REQUIRES_ONE_DATASET_SMOKE_SINGLE')
    cfg=read_settings(a.paths);out=Path(a.output).absolute()
    from full8_common import registration,expected_counts,inspect_dataset,verify_source
    regfile=out/'registration.json';reg=registration(regfile)
    if a.scope!=reg['scope_id']:raise ValueError('REQUESTED_SCOPE_DIFFERS_FROM_REGISTRATION')
    if reg['execution_settings']!=cfg:raise ValueError('EXECUTION_CONFIG_CHANGED')
    if a.command=='run':
        if not a.authorize_inference:raise RuntimeError('INFERENCE_NOT_AUTHORIZED')
        if reg['scope_id']=='smoke':raise RuntimeError('SMOKE_ROSTER_IS_NOT_A_PERFORMANCE_RUN')
        if reg['scope_id']=='full8' and not a.authorize_full8:raise RuntimeError('FULL8_NOT_AUTHORIZED')
    elif not a.authorize_gpu_smoke:raise RuntimeError('GPU_SMOKE_NOT_AUTHORIZED')
    counts=expected_counts(reg);tasks=a.datasets or list(counts)
    if not set(tasks).issubset(counts):raise ValueError('UNREGISTERED_TASK')
    if a.command in ('smoke-single',):tasks=tasks[:1]
    if a.command=='run' and all(len(inspect_dataset(regfile,d,reg=reg))==counts[d] for d in tasks):
        progress('ALL_REQUESTED_RESULTS_ALREADY_VERIFIED_NO_GPU_LOAD');return
    gpus=[a.gpu or cfg['gpus'][0]] if a.command in ('smoke-single',) else cfg['gpus']
    if not set(gpus).issubset(cfg['gpus']):raise ValueError('GPU_NOT_CONFIGURED')
    devices=inventory(cfg,gpus);publish(out/'hardware_observations'/(uuid.uuid4().hex+'.json'),dict(devices=devices,measured=True,min_free_mib_is_gate_not_capacity=cfg.get('min_free_mib',20000)))
    queue=Queue();stopped=Event()
    from full8_common import TOP4
    for d in sorted(tasks,key=lambda d:(d not in TOP4,-counts[d])):
        queue.put(d)
    def work(gpu):
        with lease(Path('/tmp')/('desc2080_'+str(os.getuid())+'_gpu_'+devices[gpu]['uuid'])):
            probe=out/'gpu_probes'/uuid.uuid4().hex
            child(cfg,devices[gpu],'gpu_probe.py',['--paths',str(Path(a.paths).absolute()),'--output',str(probe)],out,'cuda_probe_'+gpu)
            while not stopped.is_set():
                stop=os.environ.get('A10_STOP_FILE')
                if stop and Path(stop).exists():raise RuntimeError('STOP_REQUESTED_NO_NEW_DATASET')
                try:d=queue.get_nowait()
                except Empty:return
                if a.command=='run' and len(inspect_dataset(regfile,d,reg=reg))==counts[d]:continue
                inventory(cfg,[gpu])
                args=['--registration',str(regfile),'--dataset',d]
                if a.command!='run':args+=['--smoke-only']
                if a.command=='smoke-single':args+=['--single']
                if a.probe_task_id:args+=['--probe-task-id',a.probe_task_id]
                try:child(cfg,devices[gpu],'fullmethod_worker.py',args,out,d,wrapper=reg['runtime_paths']['wrapper'])
                except BaseException:
                    stopped.set()
                    stop=os.environ.get('A10_STOP_FILE')
                    if stop and not Path(stop).exists():publish(stop,dict(reason='PEER_WORKER_FAILED',time=time.time()))
                    raise
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        jobs=[pool.submit(work,g) for g in gpus]
        for j in jobs:j.result()
    progress('REQUESTED_GPU_STAGE_COMPLETE',mode=a.command,tasks=tasks,automatic_evaluation=False)
if __name__=='__main__':main()
