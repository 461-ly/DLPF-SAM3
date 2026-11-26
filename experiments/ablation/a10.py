"""Explicit stage CLI. No pipeline command and no automatic Full8."""
from a10_bootstrap import ensure_cache,enable_stack_diagnostics,lease,control_root,diagnostics
ensure_cache();enable_stack_diagnostics()
from pathlib import Path
import argparse,json,sys
from settings import read_settings,environment
from supervision import supervise,active_records
HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('preflight','prepare','smoke-single','smoke','run','status','evaluate','diagnose'))
    p.add_argument('--paths',default='server_paths.json');p.add_argument('--output',required=True)
    p.add_argument('--scope',choices=('smoke','top4','remaining4','full8'),default='smoke');p.add_argument('--datasets',nargs='+')
    p.add_argument('--gpu');p.add_argument('--probe-task-id');p.add_argument('--deep',action='store_true')
    p.add_argument('--authorize-full8',action='store_true');p.add_argument('--authorize-gpu-smoke',action='store_true');p.add_argument('--authorize-inference',action='store_true')
    a=p.parse_args();out=Path(a.output).absolute()
    if a.command=='diagnose':
        for r in active_records(out):print(json.dumps(dict(record=r,process=diagnostics(r['pid'])),indent=2))
        print('CONTROL_ROOT',control_root(out));return
    if a.command=='prepare' and a.scope=='full8' and not a.authorize_full8:p.error('Full8 prepare requires --authorize-full8')
    if a.command in ('smoke-single','smoke') and not a.authorize_gpu_smoke:p.error('GPU smoke requires --authorize-gpu-smoke')
    if a.command=='run':
        if not a.authorize_inference:p.error('Inference requires --authorize-inference')
        reg=json.loads((out/'registration.json').read_text())
        if reg.get('scope_id')=='full8' and not a.authorize_full8:p.error('Full8 run requires --authorize-full8')
    cfg=read_settings(a.paths,check_files=False);env=environment(cfg)
    script='gpu_stage.py' if a.command in ('smoke-single','smoke','run') else 'cpu_stage.py'
    args=[a.command,'--paths',str(Path(a.paths).absolute()),'--output',str(out),'--scope',a.scope]
    if a.datasets:args+=['--datasets']+a.datasets
    if a.gpu:args+=['--gpu',a.gpu]
    if a.probe_task_id:args+=['--probe-task-id',a.probe_task_id]
    for name in ('deep','authorize_full8','authorize_gpu_smoke','authorize_inference'):
        if getattr(a,name):args+=['--'+name.replace('_','-')]
    command=[cfg['python'],'-B',str(HERE/'entry.py'),'--script',str(HERE/script)]+args
    if script=='cpu_stage.py':env['CUDA_VISIBLE_DEVICES']=''
    idle=cfg.get('prepare_idle_seconds',1800) if a.command in ('prepare','evaluate') else cfg.get('preflight_idle_seconds',600)
    if script=='gpu_stage.py':idle=cfg.get('worker_idle_seconds',1200)+120
    if a.command in ('status','evaluate'):supervise(command,env,out,a.command,idle,read_only=True)
    else:
        with lease(control_root(out)/'controller'):
            supervise(command,env,out,a.command,idle)
if __name__=='__main__':
    try:main()
    except Exception as e:print('A10_STAGE_ERROR',type(e).__name__,str(e),file=sys.stderr,flush=True);raise
