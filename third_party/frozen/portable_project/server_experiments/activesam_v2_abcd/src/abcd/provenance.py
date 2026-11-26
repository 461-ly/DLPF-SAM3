from __future__ import annotations

import json
import platform
from pathlib import Path
import socket
import subprocess
import torch

from .constants import DATASETS, OFFICIAL_SIGNATURES, UPSTREAM_COMMIT, UPSTREAM_URL
from .manifest import sha256_file
from .resume import atomic_json


def build_provenance(bundle_root: Path, paths: dict, dataset_counts: dict[str,int]) -> dict:
    vendor=bundle_root/"vendor/activesam_v2"; output=Path(paths["output_root"])
    signatures={}
    for dataset in DATASETS:
        signatures[f"A/{dataset}"]=sha256_file(vendor/"signatures"/OFFICIAL_SIGNATURES[dataset])
        for row,folder in (("B","B_v2_2k"),("C","C_v2_awm_2k"),("D","D_v2_awm_fasc_2k")):
            path=Path(paths["signature_root"])/folder/f"{dataset}.npz"
            signatures[f"{row}/{dataset}"]=sha256_file(path) if path.is_file() else None
    try: gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception: gpu=None
    payload={"hostname":socket.gethostname(),"platform":platform.platform(),"python":platform.python_version(),
             "torch":torch.__version__,"cuda":torch.version.cuda,"gpu":gpu,"sam3_checkpoint_sha256":sha256_file(paths["sam3_checkpoint"]),
             "upstream_url":UPSTREAM_URL,"upstream_commit":UPSTREAM_COMMIT,"signature_sha256":signatures,
             "calibration_manifest_sha256":sha256_file(bundle_root/"manifests/calibration_coco2k.txt"),
             "experiment_code_git_commit":subprocess.run(["git","rev-parse","HEAD"],cwd=bundle_root,text=True,capture_output=True).stdout.strip() or None,
             "dataset_counts":dataset_counts}
    atomic_json(output/"provenance/run_provenance.json",payload); return payload
