"""Set cache and stack diagnostics BEFORE the unchanged wrapper imports torch."""
from a10_bootstrap import ensure_cache,enable_stack_diagnostics,progress
ensure_cache();enable_stack_diagnostics()
import argparse,runpy,sys
p=argparse.ArgumentParser();p.add_argument('--wrapper');p.add_argument('--script',required=True);a,rest=p.parse_known_args()
progress('ENTRY_BEFORE_HEAVY_IMPORT',script=a.script,wrapper=a.wrapper)
if a.wrapper:
    sys.argv=[a.wrapper,a.script]+rest;runpy.run_path(a.wrapper,run_name='__main__')
else:
    sys.argv=[a.script]+rest;runpy.run_path(a.script,run_name='__main__')
