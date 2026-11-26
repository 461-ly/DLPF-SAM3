from __future__ import annotations

from pathlib import Path
import os
import yaml


def load_yaml(path: str | Path) -> dict:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"configuration must be a mapping: {path}")
    return payload


def resolve_paths(bundle_root: str | Path, path_config: str | Path) -> dict:
    root = Path(bundle_root).resolve(); cfg = load_yaml(path_config)
    cfg["project_root"] = str(root)
    env_map = {
        "sam3_checkpoint": "SAM3_CHECKPOINT", "output_root": "OUTPUT_ROOT",
        "cache_root": "CACHE_ROOT", "signature_root": "SIGNATURE_ROOT",
    }
    for key, env in env_map.items():
        if os.environ.get(env): cfg[key] = os.environ[env]
    if os.environ.get("COCO_TRAIN2017_ROOT"):
        cfg.setdefault("data", {})["coco_train2017"] = os.environ["COCO_TRAIN2017_ROOT"]
    required = ["sam3_checkpoint", "output_root", "cache_root", "signature_root", "data"]
    missing = [x for x in required if not cfg.get(x)]
    if missing: raise RuntimeError(f"missing server paths: {missing}")
    expected_signatures = Path(cfg["output_root"]).resolve() / "calibration"
    if Path(cfg["signature_root"]).resolve() != expected_signatures:
        raise RuntimeError(f"signature_root must equal OUTPUT_ROOT/calibration: {expected_signatures}")
    return cfg


def ensure_output_root(path: str | Path) -> Path:
    target = Path(path).resolve(); marker = target / ".activesam_v2_abcd_output"
    if target.exists() and any(target.iterdir()) and not marker.is_file():
        raise RuntimeError(f"refusing nonempty unmarked output root: {target}")
    target.mkdir(parents=True, exist_ok=True)
    if not marker.exists(): marker.write_text("ACTIVE_SAM_V2_ABCD\n", encoding="utf-8")
    return target
