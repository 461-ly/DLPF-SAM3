from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import torch


def atomic_json(path: str | Path, payload: dict) -> None:
    target = Path(path); target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=target.name, suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(name, target)
    finally:
        if os.path.exists(name): os.unlink(name)


def atomic_torch(path: str | Path, payload: dict) -> None:
    target = Path(path); target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp); os.replace(tmp, target)


def load_progress(path: str | Path) -> dict:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"processed": []}


def pending_ids(all_ids, processed) -> list:
    done = set(processed)
    return [x for x in all_ids if x not in done]
