from __future__ import annotations
import argparse,json
from pathlib import Path
from _bootstrap import BUNDLE_ROOT
from abcd.config import load_yaml,resolve_paths
from abcd.constants import DATASETS

p=argparse.ArgumentParser();p.add_argument("--paths",default="configs/server_paths.yaml");a=p.parse_args()
paths=resolve_paths(BUNDLE_ROOT,BUNDLE_ROOT/a.paths);exp=load_yaml(BUNDLE_ROOT/"configs/abcd_experiment.yaml")
compat=json.loads((BUNDLE_ROOT/exp["fasc"]["compatibility_manifest"]).read_text())
print(json.dumps({"bundle":str(BUNDLE_ROOT),"data":paths["data"],"checkpoint":paths["sam3_checkpoint"],
"output":paths["output_root"],"cache":paths["cache_root"],"datasets":DATASETS,"rows":{"A":True,"B":True,"C":True,"D":bool(compat["compatible"])},
"calibration":"one command; one shared 2k manifest; per-vocabulary traversal emits B/C/D together","full8":"one traversal per dataset emits A/B/C/D together","formal_gpu_work_started":False},indent=2))
