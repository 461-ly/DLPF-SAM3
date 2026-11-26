from __future__ import annotations
import argparse,json
from pathlib import Path
from _bootstrap import BUNDLE_ROOT
from abcd.config import resolve_paths
from abcd.constants import DATASETS

p=argparse.ArgumentParser();p.add_argument("--paths",default="configs/server_paths.yaml");a=p.parse_args();paths=resolve_paths(BUNDLE_ROOT,BUNDLE_ROOT/a.paths)
root=Path(paths["output_root"]); table=(root/"tables/main_abcd.md").read_text(encoding="utf-8")
text="# ActiveSAM-v2 A/B/C/D server run\n\n"+table+"\n\nAll rows use official v2 ECD; B/C/D share one frozen 2k calibration manifest.\n"
(root/"reports").mkdir(parents=True,exist_ok=True);(root/"reports/ABCD_SERVER_RESULTS.md").write_text(text,encoding="utf-8")
