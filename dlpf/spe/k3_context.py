"""Frozen safe-K3 prompt plan under the replacement-only CPE context.

The prompt plan and K3 response arithmetic are copied from the completed
K=2/3/4 Full8 ablation.  The original generator remains the frozen K2
reference; this adapter only extends the replacement context bank to Q3.
"""

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import full8_common  # Establish the verified portable source roots.
import complement_relation
import relation_context
import role_context
from prompt_choices import load_plans, sha256
from role_context import use_role_context


HERE = Path(__file__).resolve().parent


def snapshot_selected_k3(selected, classes):
    """Extend only the old inventory limit from two safe texts to three."""
    result = {class_id: () for class_id in classes}
    seen = set()
    for key, values in selected.items():
        class_id = int(key)
        if class_id not in classes or class_id in seen:
            raise ValueError(f"invalid or duplicate selected class: {key!r}")
        seen.add(class_id)
        if isinstance(values, str) or len(values) > 3:
            raise ValueError("safe K3 selected_prompts must contain zero to three texts per class")
        if any(not isinstance(text, str) or not text.strip() for text in values):
            raise ValueError("selected_prompts contains an empty or non-string text")
        result[class_id] = tuple(values)
    return result


def build_k3_contexts(model, plan):
    # relation_context imported the old validator by name. Patch only while
    # constructing the K3 bank; the inherited source bytes remain unchanged.
    with patch.object(relation_context, "_snapshot_selected", snapshot_selected_k3):
        return complement_relation.build_contexts(model, plan)


def load_k3_plan(runtime):
    path = HERE / "prompt_choices.json"
    plan = load_plans(path, runtime.dataset, runtime.paths["bundle_root"], runtime.names)["safe_k3"]
    frozen = runtime.generator.selected_prompts
    if set(plan) != set(frozen) or any(
        tuple(plan[c][:len(frozen[c])]) != tuple(frozen[c]) or len(plan[c]) > 3
        for c in frozen
    ):
        raise ValueError("K3_PLAN_DOES_NOT_EXTEND_FROZEN_TOP2")
    return plan, sha256(path)


@contextmanager
def use_k3_replacement_context(generator, bank, plan):
    """Route A/Q1/Q2/Q3 through one bank without changing frozen Top2 code.

    The existing replacement context manager validates its full selected-text
    inventory on entry. Temporarily exposing K3 there admits the Q3 row;
    inference itself sees the original Top2 schedule and the verified K3
    extension from ``ablation_runtime``. Both references restore on exit.
    """
    original = generator.selected_prompts
    if set(plan) != set(original) or any(
        tuple(plan[c][:len(original[c])]) != tuple(original[c]) for c in original
    ):
        raise ValueError("K3_CONTEXT_PREFIX_MISMATCH")
    generator.selected_prompts = plan
    try:
        with patch.object(role_context, "_snapshot_selected", snapshot_selected_k3):
            with use_role_context(generator, bank, enabled=True):
                generator.selected_prompts = original
                try:
                    yield
                finally:
                    generator.selected_prompts = plan
    finally:
        generator.selected_prompts = original
