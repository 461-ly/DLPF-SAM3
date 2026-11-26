from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys

from .constants import UPSTREAM_COMMIT


def install_vendor(bundle_root: str | Path) -> Path:
    vendor = Path(bundle_root).resolve() / "vendor" / "activesam_v2"
    if not (vendor / "activesam" / "ecd.py").is_file():
        raise RuntimeError(f"vendored ActiveSAM-v2 is incomplete: {vendor}")
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    return vendor


def import_official(bundle_root: str | Path):
    vendor = install_vendor(bundle_root)
    activesam = importlib.import_module("activesam")
    signatures = importlib.import_module("activesam.signatures")
    ecd = importlib.import_module("activesam.ecd")
    return vendor, activesam, signatures, ecd


def verify_vendor_identity(bundle_root: str | Path) -> dict:
    path = Path(bundle_root) / "manifests" / "upstream_provenance.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["commit"] != UPSTREAM_COMMIT:
        raise RuntimeError("vendored upstream commit mismatch")
    return payload
