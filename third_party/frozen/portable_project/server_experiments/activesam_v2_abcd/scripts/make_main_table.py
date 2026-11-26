from __future__ import annotations
import argparse
from _bootstrap import BUNDLE_ROOT
from abcd.aggregate import aggregate
from abcd.config import resolve_paths

p=argparse.ArgumentParser(); p.add_argument("--paths",default="configs/server_paths.yaml"); a=p.parse_args()
paths=resolve_paths(BUNDLE_ROOT,BUNDLE_ROOT/a.paths); result=aggregate(paths["output_root"])
print(result["summaries"])
