from __future__ import annotations
import argparse
from _bootstrap import BUNDLE_ROOT
from abcd.config import resolve_paths
from abcd.manifest import build_manifest, sha256_file

p=argparse.ArgumentParser(); p.add_argument("--paths",default="configs/server_paths.yaml"); a=p.parse_args()
paths=resolve_paths(BUNDLE_ROOT,BUNDLE_ROOT/a.paths)
target=BUNDLE_ROOT/"manifests/calibration_coco2k.txt"
rows=build_manifest(paths["data"]["coco_train2017"],target)
print(f"{target}: {len(rows)} rows, sha256={sha256_file(target)}")
