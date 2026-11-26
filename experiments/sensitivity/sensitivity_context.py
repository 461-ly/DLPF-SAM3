"""Route Q4 through the SPE references from the deployed K3 text inventory."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import re
from unittest.mock import patch

import torch

import role_context
from k3_context import load_k3_plan
from prompt_choices import load_plans


def load_sweep_plans(runtime):
    k3, digest = load_k3_plan(runtime)
    path = Path(__file__).with_name("prompt_choices.json")
    k4 = load_plans(path, runtime.dataset, runtime.paths["bundle_root"], runtime.names)["safe_k4"]
    if set(k3) != set(k4) or any(
            tuple(k4[c][:len(k3[c])]) != tuple(k3[c]) or
            len(k4[c]) not in (len(k3[c]), 4) or
            (len(k4[c]) == 4 and len(k3[c]) != 3) for c in k3):
        raise ValueError("K4_MUST_EXTEND_THE_DEPLOYED_K3_PLAN")
    return k3, k4, digest


@torch.inference_mode()
def add_fourth_context(bank, plan, *, pool_fn=None):
    """Preserve all K3 context tensors and append one row for each new Q4."""
    if pool_fn is None:
        from activesam.prompts import mean_token_embedding
        pool_fn = mean_token_embedding

    def text_key(text):
        return re.sub(r"\s+", " ", text.strip()).casefold()

    model = bank.model
    projection = model.sam3.backbone.language_backbone.resizer
    encoder = model.text_encoder
    old_cache = encoder.cache
    encoder.cache = {key: dict(value) for key, value in old_cache.items()}
    mapping = dict(bank.auxiliary_rows)
    extras, masks, provenance = [], [], []
    pooled = {}
    try:
        for c in sorted(plan):
            if len(plan[c]) < 4:
                continue
            text = plan[c][3]
            if (c, text) in mapping:
                raise ValueError("DUPLICATE_Q4_TEXT")
            representative = bank.representative_prompt[c]
            row = bank.anchor_bank.tokens[representative].clone()
            mask = bank.anchor_bank.mask[representative].clone()
            sources = [name for name in bank.metadata["prototype_sources"][str(c)]
                       if text_key(name) != text_key(text)]
            for name in sources:
                if name not in pooled:
                    with torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
                        value = pool_fn(encoder([name])).float()
                    if value.ndim != 2 or value.shape[0] != 1 or not torch.isfinite(value).all():
                        raise ValueError("INVALID_FROZEN_Q4_CONTEXT_SOURCE")
                    pooled[name] = value[0]
            if sources:
                mean = torch.stack([pooled[name] for name in sources]).mean(0)
                row[0] = projection(mean[None].to(projection.weight.dtype)).float()[0]
                mask[0] = False
            else:
                row[0] = 0
                mask[0] = True
            if not torch.isfinite(row).all():
                raise ValueError("NONFINITE_Q4_CONTEXT")
            mapping[c, text] = len(bank.auxiliary_rows) + len(extras)
            extras.append(row)
            masks.append(mask)
            provenance.append(dict(class_id=c, text=text, own_sources=sources,
                                   reference_classes=bank.metadata["reference_classes"][str(c)]))
    finally:
        encoder.cache = old_cache
    old = bank.auxiliary_bank
    tokens = torch.cat([old.tokens, torch.stack(extras)]) if extras else old.tokens
    mask = torch.cat([old.mask, torch.stack(masks)]) if masks else old.mask
    metadata = dict(bank.metadata, q4_context_rows=provenance,
        deployed_k3_candidate_tokens_sha256=bank.metadata["candidate_tokens_sha256"],
        candidate_tokens_sha256=role_context._tensor_hash(torch.cat([bank.anchor_bank.tokens, tokens])),
        candidate_mask_sha256=role_context._tensor_hash(torch.cat([bank.anchor_bank.mask, mask])))
    return replace(bank, auxiliary_bank=role_context.ContextBank(tokens, mask), auxiliary_rows=mapping,
                   selected_prompts={c: tuple(texts) for c, texts in plan.items()}, metadata=metadata)


@contextmanager
def sweep_context(generator, bank):
    """Open the checked K4 routing table while keeping the frozen Top2 schedule."""
    top2 = generator.selected_prompts
    selected = bank.selected_prompts

    def validate(current, classes):
        if set(current) != classes or {c: tuple(q) for c, q in current.items()} != selected:
            raise ValueError("SPE_SWEEP_CONTEXT_PLAN_MISMATCH")
        return selected

    generator.selected_prompts = selected
    try:
        with patch.object(role_context, "_snapshot_selected", validate):
            with role_context.use_role_context(generator, bank):
                generator.selected_prompts = top2
                yield
    finally:
        generator.selected_prompts = top2
