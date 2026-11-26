from __future__ import annotations
import argparse,json
from pathlib import Path
from _bootstrap import BUNDLE_ROOT
from abcd.config import resolve_paths
from abcd.constants import DATASETS
from abcd.provenance import build_provenance

p=argparse.ArgumentParser();p.add_argument("--paths",default="configs/server_paths.yaml");a=p.parse_args()
paths=resolve_paths(BUNDLE_ROOT,BUNDLE_ROOT/a.paths);root=Path(paths["output_root"])
counts={d:json.loads((root/"eval"/d/"results.json").read_text())["images"] for d in DATASETS}
print(json.dumps(build_provenance(BUNDLE_ROOT,paths,counts),indent=2))
