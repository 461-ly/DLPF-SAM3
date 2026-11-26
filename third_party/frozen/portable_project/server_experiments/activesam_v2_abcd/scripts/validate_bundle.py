from __future__ import annotations
import hashlib
from pathlib import Path
from _bootstrap import BUNDLE_ROOT

manifest=BUNDLE_ROOT/"SERVER_BUNDLE_MANIFEST.txt"
if not manifest.is_file(): raise FileNotFoundError(manifest)
rows=manifest.read_text(encoding="utf-8").splitlines()
if rows[0]!="relative_path\tsize_bytes\tsha256": raise RuntimeError("bad manifest header")
for row in rows[1:]:
 relative,size,digest=row.split("\t");path=BUNDLE_ROOT/relative
 if not path.is_file() or path.stat().st_size!=int(size): raise RuntimeError(f"size/path mismatch: {relative}")
 if hashlib.sha256(path.read_bytes()).hexdigest()!=digest: raise RuntimeError(f"hash mismatch: {relative}")
print(f"BUNDLE_VALIDATION_PASS files={len(rows)-1}")
