from __future__ import annotations

import json
from pathlib import Path


def load_selected_prompts(path: str | Path, expected_class_names: list[str]) -> dict[int, list[str]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("protocol") != "stage10_frozen_text_only_hard_sdg_top2":
        raise RuntimeError("unexpected auxiliary-prompt protocol")
    rows = payload["classes"]
    names = [str(row["class_name"]) for row in rows]
    if names != list(expected_class_names):
        raise RuntimeError("selected-prompt class order does not match v2 evaluation vocabulary")
    output = {}
    for class_id, row in enumerate(rows):
        if int(row["class_id"]) != class_id:
            raise RuntimeError("selected-prompt class IDs are not contiguous")
        prompts = [str(x) for x in row["selected_prompts"]]
        if len(prompts) > 2:
            raise RuntimeError("frozen AWM accepts at most two auxiliary prompts")
        output[class_id] = prompts
    return output
