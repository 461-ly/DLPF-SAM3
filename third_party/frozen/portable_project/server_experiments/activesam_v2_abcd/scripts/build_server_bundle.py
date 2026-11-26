from __future__ import annotations

import hashlib
from pathlib import Path
import zipfile

from _bootstrap import BUNDLE_ROOT

MANIFEST = BUNDLE_ROOT / "SERVER_BUNDLE_MANIFEST.txt"
ARCHIVE = BUNDLE_ROOT.parent / "activesam_v2_abcd_server_bundle.zip"


def sha(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda:handle.read(1024*1024),b""): digest.update(block)
    return digest.hexdigest()


def included(path: Path) -> bool:
    relative=path.relative_to(BUNDLE_ROOT)
    if path==MANIFEST or "__pycache__" in relative.parts or path.suffix==".pyc": return False
    if relative.parts and relative.parts[0] in {"outputs","work_dirs","logs"} and path.name!=".gitkeep": return False
    return path.name not in {"server_paths.yaml"} and path.suffix not in {".zip",".gz"}


files=sorted((p for p in BUNDLE_ROOT.rglob("*") if p.is_file() and included(p)),
             key=lambda p:p.relative_to(BUNDLE_ROOT).as_posix())
lines=["relative_path\tsize_bytes\tsha256"]
lines += [f"{p.relative_to(BUNDLE_ROOT).as_posix()}\t{p.stat().st_size}\t{sha(p)}" for p in files]
MANIFEST.write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
if ARCHIVE.exists(): ARCHIVE.unlink()
with zipfile.ZipFile(ARCHIVE,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
    for path in files+[MANIFEST]:
        archive.write(path,(Path(BUNDLE_ROOT.name)/path.relative_to(BUNDLE_ROOT)).as_posix())
digest=sha(ARCHIVE)
(ARCHIVE.with_suffix(ARCHIVE.suffix+".sha256")).write_text(f"{digest}  {ARCHIVE.name}\n",encoding="ascii")
print(f"manifest={MANIFEST} files={len(files)} sha256={sha(MANIFEST)}")
print(f"archive={ARCHIVE} bytes={ARCHIVE.stat().st_size} sha256={digest}")
