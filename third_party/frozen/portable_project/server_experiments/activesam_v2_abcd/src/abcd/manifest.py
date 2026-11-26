from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def official_pool_order(image_root: str | Path, stride: int = 12) -> list[Path]:
    root = Path(image_root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    images = sorted(p for p in root.rglob("*.jpg") if p.is_file())
    if len(images) != 118287:
        raise RuntimeError(f"expected 118287 COCO train2017 RGB files, found {len(images)}")
    return images[::stride]


def evenly_spaced(items: list[Path], count: int = 2000) -> list[Path]:
    if len(items) < count:
        raise ValueError("candidate pool is too small")
    if count == 1:
        return [items[0]]
    indices = [(i * (len(items) - 1)) // (count - 1) for i in range(count)]
    if len(set(indices)) != count:
        raise AssertionError("evenly-spaced selection produced duplicate indices")
    return [items[i] for i in indices]


def build_manifest(image_root: str | Path, output: str | Path) -> list[str]:
    root = Path(image_root).resolve()
    selected = evenly_spaced(official_pool_order(root), 2000)
    relative = [p.relative_to(root).as_posix() for p in selected]
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        existing = [x.strip() for x in target.read_text(encoding="utf-8").splitlines() if x.strip()]
        if existing != relative:
            raise RuntimeError(f"existing calibration manifest differs: {target}")
        return existing
    target.write_text("\n".join(relative) + "\n", encoding="utf-8", newline="\n")
    return relative


def load_manifest(image_root: str | Path, manifest: str | Path) -> list[Path]:
    root = Path(image_root).resolve(); path = Path(manifest)
    rows = [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(rows) != 2000 or len(rows) != len(set(rows)):
        raise RuntimeError("calibration manifest must contain exactly 2000 unique rows")
    resolved = []
    for row in rows:
        candidate = (root / row).resolve()
        if root not in candidate.parents:
            raise RuntimeError(f"manifest path escapes COCO root: {row}")
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        resolved.append(candidate)
    return resolved
