from __future__ import annotations
import argparse,shutil
from pathlib import Path
from _bootstrap import BUNDLE_ROOT
from abcd.config import resolve_paths

p=argparse.ArgumentParser();p.add_argument("--paths",default="configs/server_paths.yaml");a=p.parse_args()
paths=resolve_paths(BUNDLE_ROOT,BUNDLE_ROOT/a.paths);target=Path(paths["output_root"]).resolve()
if target in (Path("/").resolve(),BUNDLE_ROOT.parent.resolve(),BUNDLE_ROOT.resolve()) or len(target.parts)<3:
    raise RuntimeError(f"refusing unsafe --fresh target: {target}")
marker=target/".activesam_v2_abcd_output"
if target.exists() and not marker.is_file(): raise RuntimeError(f"refusing unmarked output root: {target}")
if target.exists(): shutil.rmtree(target)
target.mkdir(parents=True);marker.write_text("ACTIVE_SAM_V2_ABCD\n",encoding="utf-8")
print(f"fresh experiment output initialized: {target}")
