from __future__ import annotations
import argparse,json,platform,socket,subprocess
from pathlib import Path
import torch
from _bootstrap import BUNDLE_ROOT
from abcd.config import load_yaml,resolve_paths
from abcd.constants import DATASETS,OFFICIAL_SIGNATURES,UPSTREAM_COMMIT
from abcd.manifest import load_manifest,sha256_file
from abcd.official import import_official,verify_vendor_identity

p=argparse.ArgumentParser(); p.add_argument("--paths",default="configs/server_paths.yaml"); a=p.parse_args()
paths=resolve_paths(BUNDLE_ROOT,BUNDLE_ROOT/a.paths); experiment=load_yaml(BUNDLE_ROOT/"configs/abcd_experiment.yaml")
vendor,_,sig,ecd=import_official(BUNDLE_ROOT); upstream=verify_vendor_identity(BUNDLE_ROOT)
checks={"hostname":socket.gethostname(),"platform":platform.platform(),"python":platform.python_version(),
"torch":torch.__version__,"cuda_available":torch.cuda.is_available(),"cuda":torch.version.cuda,
"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,"upstream_commit":upstream["commit"],
"checkpoint_exists":Path(paths["sam3_checkpoint"]).is_file(),"datasets":{},"official_signatures":{},
"fasc_compatibility":json.loads((BUNDLE_ROOT/experiment["fasc"]["compatibility_manifest"]).read_text())}
for d in DATASETS:
 checks["datasets"][d]=Path(paths["data"][d]).is_dir()
 s=vendor/"signatures"/OFFICIAL_SIGNATURES[d]; checks["official_signatures"][d]={"exists":s.is_file(),"sha256":sha256_file(s) if s.is_file() else None}
manifest=BUNDLE_ROOT/"manifests/calibration_coco2k.txt"
checks["calibration_manifest"]={"exists":manifest.is_file()}
if manifest.is_file(): checks["calibration_manifest"].update(rows=len(load_manifest(paths["data"]["coco_train2017"],manifest)),sha256=sha256_file(manifest))
checks["coco_train2017_exists"]=Path(paths["data"]["coco_train2017"]).is_dir()
critical=checks["cuda_available"] and checks["checkpoint_exists"] and checks["coco_train2017_exists"] and all(checks["datasets"].values()) and all(x["exists"] for x in checks["official_signatures"].values())
checks["status"]="PASS" if critical else "FAIL"; print(json.dumps(checks,indent=2));
if not critical: raise SystemExit(2)
