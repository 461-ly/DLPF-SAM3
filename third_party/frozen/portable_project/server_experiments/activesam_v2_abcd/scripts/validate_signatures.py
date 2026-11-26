from __future__ import annotations
import argparse,json
from pathlib import Path
from _bootstrap import BUNDLE_ROOT
from abcd.config import resolve_paths
from abcd.constants import DATASETS
from abcd.model_factory import class_names
from abcd.official import import_official

p=argparse.ArgumentParser();p.add_argument("--paths",default="configs/server_paths.yaml");a=p.parse_args()
paths=resolve_paths(BUNDLE_ROOT,BUNDLE_ROOT/a.paths);vendor,_,smod,_=import_official(BUNDLE_ROOT);root=Path(paths["signature_root"])
for d in DATASETS:
 names=class_names(vendor/"configs"/f"cls_{d}.txt")
 for row,folder in (("B","B_v2_2k"),("C","C_v2_awm_2k"),("D","D_v2_awm_fasc_2k")):
  path=root/folder/f"{d}.npz"
  if not path.is_file():
   if row=="D": continue
   raise FileNotFoundError(path)
  sig=smod.Signatures.load(path)
  if sig.meta.get("class_order")!=names or sig.R_a.shape!=(len(names),len(names)): raise RuntimeError(f"class-order/shape mismatch: {path}")
  print(f"PASS {row} {d} {path}")
