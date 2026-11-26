"""Standard-library bootstrap, scratch diagnostics and owned-process leases."""
from pathlib import Path
from contextlib import contextmanager
import hashlib,json,os,sys,tempfile,time,uuid,faulthandler

def ensure_cache():
    raw=os.environ.get('XDG_CACHE_HOME')
    if not raw:
        base='/tmp' if os.name=='posix' else None
        raw=tempfile.mkdtemp(prefix='desc2080_',dir=base)
        os.environ['XDG_CACHE_HOME']=raw
    root=Path(raw).absolute();root.mkdir(parents=True,exist_ok=True)
    if os.name=='posix' and root.stat().st_uid!=os.getuid():raise RuntimeError('CACHE_NOT_OWNED_BY_CURRENT_UID')
    if not os.access(root,os.W_OK):raise RuntimeError('CACHE_NOT_WRITABLE')
    os.environ.update(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1')
    for name,leaf in [('TRITON_CACHE_DIR','triton'),('TORCH_EXTENSIONS_DIR','torch_extensions'),('CUDA_CACHE_PATH','cuda')]:
        target=root/leaf;target.mkdir(exist_ok=True);os.environ[name]=str(target)
    return root

def publish(path,value):
    value=json.loads(json.dumps(value,allow_nan=False)) # JSON tuples/lists are one identity
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if json.loads(path.read_text())!=value:raise RuntimeError('EXISTING_OUTPUT_DIFFERS:'+str(path))
        return
    temp=path.with_name(path.name+'.tmp.'+uuid.uuid4().hex)
    with temp.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.link(temp,path);temp.unlink()

def progress(stage,**detail):
    value=dict(stage=stage,time=time.time(),pid=os.getpid(),**detail)
    raw=os.environ.get('A10_PROGRESS_FILE')
    if raw:
        p=Path(raw);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp.'+uuid.uuid4().hex)
        tmp.write_text(json.dumps(value),encoding='utf-8');os.replace(tmp,p) # scratch snapshot ONLY
    print('A10_PHASE',json.dumps(value),flush=True)

def diagnostics(pid):
    try:
        base=Path('/proc')/str(pid);stat=(base/'stat').read_text();tail=stat.rsplit(')',1)[1].split()
        return dict(pid=pid,uid=base.stat().st_uid,state=tail[0],start_ticks=tail[19],
            wchan=(base/'wchan').read_text().strip(),command=(base/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace'))
    except (OSError,IndexError):return dict(pid=pid,alive=False)

def owned_alive(record):
    actual=diagnostics(record['pid'])
    return (actual.get('start_ticks')==record.get('start_ticks') and actual.get('uid')==record.get('uid')
            and actual.get('uid')==os.getuid()) if os.name=='posix' else False

def control_root(output):
    uid=os.getuid() if hasattr(os,'getuid') else 'windows'
    key=hashlib.sha256(os.path.abspath(str(output)).encode()).hexdigest()[:24]
    root=Path('/tmp' if os.name=='posix' else tempfile.gettempdir())/f'desc2080_{uid}_control'/key
    root.mkdir(parents=True,exist_ok=True)
    if os.name=='posix' and root.stat().st_uid!=uid:raise RuntimeError('CONTROL_ROOT_WRONG_OWNER')
    return root

@contextmanager
def lease(path):
    # Same-host locks avoid NFS lock-manager waits; formal data stays on output FS.
    physical=control_root(Path(path).absolute()).joinpath('lease.lock') if os.name=='posix' else Path(path)
    physical.parent.mkdir(parents=True,exist_ok=True)
    with physical.open('a+b') as f:
        if os.name=='posix':
            import fcntl
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError as e:raise RuntimeError('RUN_LOCK_BUSY:'+str(path)) from e
        else:
            import msvcrt
            if not physical.stat().st_size:f.write(b'0');f.flush()
            f.seek(0)
            try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as e:raise RuntimeError('RUN_LOCK_BUSY:'+str(path)) from e
        try:yield
        finally:
            if os.name=='posix':fcntl.flock(f,fcntl.LOCK_UN)
            else:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

def enable_stack_diagnostics():
    faulthandler.enable()
