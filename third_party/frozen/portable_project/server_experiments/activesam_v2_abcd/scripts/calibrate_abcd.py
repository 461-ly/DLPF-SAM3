from __future__ import annotations
import argparse
from _bootstrap import BUNDLE_ROOT
from abcd.calibration import run_calibration_dataset
from abcd.config import ensure_output_root, load_yaml, resolve_paths
from abcd.constants import DATASETS

p=argparse.ArgumentParser(); p.add_argument("--paths",default="configs/server_paths.yaml")
p.add_argument("--datasets",default=",".join(DATASETS)); p.add_argument("--smoke",action="store_true")
a=p.parse_args(); paths=resolve_paths(BUNDLE_ROOT,BUNDLE_ROOT/a.paths)
ensure_output_root(paths["output_root"])
experiment=load_yaml(BUNDLE_ROOT/"configs/abcd_experiment.yaml")
for dataset in [x.strip() for x in a.datasets.split(",") if x.strip()]:
    if dataset not in DATASETS: raise ValueError(dataset)
    run_calibration_dataset(BUNDLE_ROOT,dataset,paths,experiment,smoke=a.smoke)
