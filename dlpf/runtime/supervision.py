from pathlib import Path
import json,os,subprocess,sys,time,uuid
from a10_bootstrap import control_root,diagnostics,owned_alive,publish

def active_records(output):
    root=control_root(output);records=[]
    for p in (root/'children').glob('*.json'):
        r=json.loads(p.read_text())
        if owned_alive(r):records.append(r)
    return records

def register_child(output,pid,command,log,progress_file):
    record=dict(**diagnostics(pid),command_requested=command,log=str(log),progress_file=str(progress_file),started=time.time())
    if record.get('alive') is False:return record
    root=control_root(output);publish(root/'children'/(str(pid)+'_'+str(record.get('start_ticks'))+'.json'),record)
    return record

def supervise(command,env,output,label,idle_seconds,*,read_only=False):
    if not read_only:
        active=active_records(output)
        if active:raise RuntimeError('OWNED_CHILD_STILL_ALIVE_NO_DUPLICATE_START:'+json.dumps(active))
    invocation=uuid.uuid4().hex;root=control_root(output)/'attempts'/invocation;root.mkdir(parents=True)
    scratch=Path(env['XDG_CACHE_HOME'])/'logs'/invocation;scratch.mkdir(parents=True)
    log=scratch/(label+'.log');pf=root/'progress.json';stop=root/'stop_requested.json'
    env=dict(env,A10_PROGRESS_FILE=str(pf),A10_STOP_FILE=str(stop),A10_OUTPUT_ROOT=str(output))
    pf.write_text(json.dumps(dict(stage='SPAWNING',time=time.time(),command=command)))
    print('STAGE_START',label,'scratch_log='+str(log),'progress='+str(pf),flush=True)
    with log.open('xb') as stream:
        child=subprocess.Popen(command,env=env,stdout=stream,stderr=subprocess.STDOUT)
        record=register_child(output,child.pid,command,log,pf)
        print('OWNED_CHILD',json.dumps(record),flush=True)
        last_print=0
        while child.poll() is None:
            now=time.time()
            try:state=json.loads(pf.read_text())
            except (OSError,ValueError):state=dict(stage='PROGRESS_UNAVAILABLE',time=now)
            if now-last_print>=30:
                print('STAGE_HEARTBEAT',label,json.dumps(dict(progress=state,process=diagnostics(child.pid))),flush=True);last_print=now
            if now-state.get('time',now)>idle_seconds:
                publish(stop,dict(reason='NO_GENUINE_PROGRESS_TIMEOUT',time=now,pid=child.pid))
                publish(root/'timeout.json',dict(label=label,record=record,progress=state,process=diagnostics(child.pid),child_killed=False,automatic_retry=False))
                raise RuntimeError('NO_PROGRESS_CHILD_MAY_STILL_RUN: PID='+str(child.pid)+' log='+str(log)+'; use diagnose, do not repeat launch')
            time.sleep(2)
    # Child writes durable research outputs. Logs are copied only AFTER exit.
    dst=Path(output)/'stage_logs'/invocation;dst.mkdir(parents=True,exist_ok=False)
    (dst/(label+'.log')).write_bytes(log.read_bytes())
    publish(dst/'exit.json',dict(label=label,returncode=child.returncode,record=record,temporary_log=str(log)))
    print('STAGE_EXIT',label,child.returncode,'durable_log='+str(dst/(label+'.log')),flush=True)
    if child.returncode:
        print('\n'.join(log.read_text(errors='replace').splitlines()[-25:]),flush=True)
        raise RuntimeError('STAGE_FAILED:'+label+':'+str(child.returncode))
