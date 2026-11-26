"""GT-free role-conditioned replacement for the frozen ActiveSAM-v2 CPE.

The frozen SAM3 TextEncoder, its mean-token pooling, and its existing resizer
are reused.  A reads Q1/Q2; Q1 reads the representative A/Q2; Q2 reads A/Q1.
Each valid complementary text produces one cosine-softmax-weighted token,
with weighting *before* the projection, as in ContextTokens._neighbor_tokens.
There is no training, new text, WordNet lookup, cross-class fallback, or GT.

The original context slot count is retained.  At most its first two slots are
valid; all unused slots are zero and padding-masked.  This changes the valid
token count as well as token content and must not be reported as a pure
content-only comparison (nor as a simple deletion of the original context).
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import wraps
import hashlib
import json
import re
from typing import Callable, Mapping, Sequence

import torch


def _json_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _tensor_hash(value: torch.Tensor) -> str:
    cpu = value.detach().contiguous().cpu()
    header = f"{cpu.dtype}:{tuple(cpu.shape)}:".encode("ascii")
    return hashlib.sha256(header + cpu.view(torch.uint8).numpy().tobytes()).hexdigest()


def _snapshot_selected(selected: Mapping[int, Sequence[str]], classes: set[int]):
    result = {class_id: () for class_id in classes}
    seen = set()
    for key, values in selected.items():
        class_id = int(key)
        if class_id not in classes or class_id in seen:
            raise ValueError(f"invalid or duplicate selected class: {key!r}")
        seen.add(class_id)
        if isinstance(values, str) or len(values) > 2:
            raise ValueError("selected_prompts must contain zero, one, or two frozen texts per class")
        if any(not isinstance(text, str) or not text.strip() for text in values):
            raise ValueError("selected_prompts contains an empty or non-string text")
        result[class_id] = tuple(values)
    return result


@dataclass(frozen=True)
class ContextBank:
    """Same callable interface and tensor layout as the original ContextTokens."""

    tokens: torch.Tensor  # [number of rows, original slots, projected width]
    mask: torch.Tensor  # [number of rows, original slots], True means padding

    def __call__(self, prompt_ids: torch.Tensor):
        if prompt_ids.ndim != 1 or prompt_ids.dtype != torch.long:
            raise ValueError("context prompt IDs must be a one-dimensional LongTensor")
        if prompt_ids.numel() and (int(prompt_ids.min()) < 0 or int(prompt_ids.max()) >= len(self.tokens)):
            raise ValueError("context prompt ID is outside the actual vocabulary")
        return self.tokens[prompt_ids].transpose(0, 1), self.mask[prompt_ids]


@dataclass(frozen=True)
class RoleContextBundle:
    anchor_bank: ContextBank
    auxiliary_bank: ContextBank
    auxiliary_rows: dict[tuple[int, str], int]
    representative_prompt: dict[int, int]
    selected_prompts: dict[int, tuple[str, ...]]
    metadata: dict
    model: object
    original_context: object


@torch.inference_mode()
def build_role_context(
    model,
    selected_prompts: Mapping[int, Sequence[str]],
    *,
    scope: str = "replace_all",
    num_neighbors: int | None = None,
    canonicalize_fn: Callable[[str], str] | None = None,
    mean_token_embedding_fn: Callable[[dict], torch.Tensor] | None = None,
) -> RoleContextBundle:
    """Build independent banks once, using only the frozen vocabulary/selection.

    The two optional functions permit CPU-only tests; production defaults are
    imported directly from the frozen activesam.prompts implementation.
    Texts are encoded individually, retaining the encoder's existing cached
    embeddings when available.  Only a private copy of its cache mappings is
    extended, and the exact original cache object is restored even on failure.
    Shared cached tensor values are read only, as in the frozen TextEncoder.
    """
    if canonicalize_fn is None or mean_token_embedding_fn is None:
        from activesam.prompts import canonicalize, mean_token_embedding
        canonicalize_fn = canonicalize_fn or canonicalize
        mean_token_embedding_fn = mean_token_embedding_fn or mean_token_embedding

    original = model.context
    if original.tokens.ndim != 3 or original.mask.shape != original.tokens.shape[:2]:
        raise ValueError("original context tensors have an unexpected shape")
    names = tuple(model.prompts)
    class_ids = tuple(int(c) for c in model.class_of_prompt.detach().cpu().tolist())
    if len(names) != len(class_ids) or len(names) != len(original.tokens):
        raise ValueError("prompt names, class_of_prompt and original context rows do not align")
    if original.mask.dtype != torch.bool:
        raise ValueError("original context mask must be boolean")
    slots, width = original.tokens.shape[1:]
    if scope not in {"replace_all", "replace_hypernyms"}:
        raise ValueError(f"unsupported context replacement scope: {scope!r}")
    if scope == "replace_hypernyms":
        if not isinstance(num_neighbors, int) or isinstance(num_neighbors, bool) or num_neighbors < 0:
            raise ValueError("replace_hypernyms requires the actual nonnegative num_neighbors")
        preserved_slots = num_neighbors
    else:
        preserved_slots = 0
    if slots - preserved_slots < 2:
        raise ValueError("role context requires at least two replaceable original context slots")
    representative = {}
    for prompt_id, class_id in enumerate(class_ids):
        representative.setdefault(class_id, prompt_id)
    if not representative:
        raise ValueError("the frozen vocabulary is empty")
    selected = _snapshot_selected(selected_prompts, set(representative))

    def canonical_key(text):
        return re.sub(r"\s+", " ", canonicalize_fn(text).strip()).casefold()

    # Each source list contains only this role's two complementary roles.
    specs = []
    for prompt_id, (name, class_id) in enumerate(zip(names, class_ids)):
        sources = [(f"Q{slot + 1}", text) for slot, text in enumerate(selected[class_id])]
        specs.append({"role": "A", "text": name, "class_id": class_id,
                      "prompt_id": prompt_id, "sources": sources})
    auxiliary_rows = {}
    for class_id in sorted(representative):
        q = selected[class_id]
        anchor = names[representative[class_id]]
        for slot, text in enumerate(q):
            key = (class_id, text)
            if key in auxiliary_rows:
                # Identical Q1/Q2 texts have identical valid complements after
                # current-text exclusion; one row safely serves both calls.
                specs[len(names) + auxiliary_rows[key]]["roles"].append(f"Q{slot + 1}")
                continue
            auxiliary_rows[key] = len(specs) - len(names)
            sources = [("A", anchor)] + [(f"Q{other + 1}", candidate)
                                        for other, candidate in enumerate(q) if other != slot]
            specs.append({"role": f"Q{slot + 1}", "roles": [f"Q{slot + 1}"],
                          "text": text, "class_id": class_id,
                          "representative_prompt_id": representative[class_id], "sources": sources})

    projection = model.sam3.backbone.language_backbone.resizer
    encoder = model.text_encoder
    original_cache = encoder.cache
    # Clone mappings, not cached tensor storage: TextEncoder concatenates its
    # values and never writes to them, and cloning a full GPU cache is wasteful.
    private_cache = {key: dict(value) for key, value in original_cache.items()}
    encoder.cache = private_cache
    pooled = {}
    try:
        device_type = torch.device(model.device).type
        for text in dict.fromkeys(spec["text"] for spec in specs):
            autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device_type == "cuda" else nullcontext()
            with autocast:
                embedding = mean_token_embedding_fn(encoder([text])).float()
            if embedding.ndim != 2 or embedding.shape[0] != 1:
                raise ValueError("mean_token_embedding must return [number of texts, width]")
            pooled[text] = embedding[0]

        tokens = original.tokens.new_zeros((len(specs), slots, width), dtype=torch.float32)
        mask = torch.ones((len(specs), slots), dtype=torch.bool, device=original.mask.device)
        records = []
        for row, spec in enumerate(specs):
            original_row = spec.get("prompt_id", spec.get("representative_prompt_id"))
            if preserved_slots:
                tokens[row, :preserved_slots] = original.tokens[original_row, :preserved_slots]
                mask[row, :preserved_slots] = original.mask[original_row, :preserved_slots]
            current_key = canonical_key(spec["text"])
            seen, kept, excluded = set(), [], []
            for role, source in spec["sources"]:
                source_key = canonical_key(source)
                if source_key == current_key:
                    excluded.append({"role": role, "text": source, "reason": "same_canonical_as_current"})
                elif source_key in seen:
                    excluded.append({"role": role, "text": source, "reason": "duplicate_canonical_source"})
                else:
                    seen.add(source_key)
                    kept.append((role, source))
            weights = []
            if kept:
                candidates = torch.stack([pooled[text] for _, text in kept])
                query = pooled[spec["text"]]
                unit_query = query / query.norm().clamp_min(1e-8)
                unit_candidates = candidates / candidates.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                similarity = unit_candidates @ unit_query
                weight = similarity.softmax(dim=0)
                # The original neighbor algorithm projects weighted embeddings;
                # projection(weighted vector) differs from weight * projection(vector)
                # whenever the frozen resizer has a bias.
                weighted = candidates * weight[:, None]
                projected = projection(weighted.to(projection.weight.dtype)).float()
                if projected.shape != (len(kept), width):
                    raise ValueError("frozen resizer width differs from original context width")
                tokens[row, preserved_slots:preserved_slots + len(kept)] = projected
                mask[row, preserved_slots:preserved_slots + len(kept)] = False
                weights = weight.detach().cpu().tolist()
            records.append({**{key: value for key, value in spec.items() if key != "sources"},
                            "valid_tokens": int((~mask[row]).sum()),
                            "complementary_valid_tokens": len(kept),
                            "preserved_neighbor_valid_tokens": int((~mask[row, :preserved_slots]).sum()),
                            "sources": [{"role": role, "text": text, "canonical": canonical_key(text),
                                         "softmax_weight": float(weight)}
                                        for (role, text), weight in zip(kept, weights)],
                            "excluded_sources": excluded})
    finally:
        encoder.cache = original_cache

    anchor_bank = ContextBank(tokens[:len(names)], mask[:len(names)])
    auxiliary_bank = ContextBank(tokens[len(names):], mask[len(names):])
    original_counts = (~original.mask).sum(dim=1).detach().cpu().tolist()
    new_anchor_counts = (~anchor_bank.mask).sum(dim=1).detach().cpu().tolist()
    new_q_counts = (~auxiliary_bank.mask).sum(dim=1).detach().cpu().tolist()
    source_payload = {"anchors": list(zip(range(len(names)), class_ids, names)),
                      "selected_prompts": selected,
                      "role_sources": [{key: value for key, value in record.items()
                                        if key != "softmax_weight"} for record in records]}
    metadata = {
        "protocol": "frozen_role_conditioned_complementary_text_context_v1",
        "scope": scope, "preserved_neighbor_slots": preserved_slots,
        "gt_free": True, "training": False, "new_model": False,
        "source": "frozen SAM3 TextEncoder + mean_token_embedding + existing language_backbone.resizer",
        "selection": "unchanged frozen selected_prompts; no replacement or replenishment",
        "routing": {"A": ["Q1", "Q2"], "Q1": ["representative A", "Q2"], "Q2": ["representative A", "Q1"]},
        "auxiliary_anchor_rule": "first actual prompt ID of the same class, matching V2ABCDScoreGenerator.representative_prompt",
        "weighting": "softmax(cosine(current, valid complementary texts)); projection(embedding * weight)",
        "deduplication": "frozen canonicalize + whitespace normalization + casefold; remove current and duplicate sources",
        "slot_order": "complementary role order; no cross-class nearest-neighbor search",
        "original_slot_count": int(slots), "candidate_slot_count": int(slots),
        "candidate_max_valid_tokens": preserved_slots + 2,
        "candidate_max_complementary_valid_tokens": 2,
        "comparison_note": "content and valid-token count change; original padded slot shape is retained",
        "original_anchor_valid_tokens": original_counts,
        "candidate_anchor_valid_tokens": new_anchor_counts,
        "candidate_auxiliary_valid_tokens": new_q_counts,
        "original_auxiliary_valid_tokens": [int(original_counts[record["representative_prompt_id"]])
                                             for record in records[len(names):]],
        "anchor_prompts_sha256": _json_hash(list(zip(range(len(names)), class_ids, names))),
        "selected_prompts_sha256": _json_hash(selected),
        "source_text_sha256": _json_hash(source_payload),
        "original_tokens_sha256": _tensor_hash(original.tokens),
        "original_mask_sha256": _tensor_hash(original.mask),
        "candidate_tokens_sha256": _tensor_hash(tokens),
        "candidate_mask_sha256": _tensor_hash(mask),
        "text_encoding_batch_size": 1, "original_cache_restored": encoder.cache is original_cache,
        "rows": records,
    }
    return RoleContextBundle(anchor_bank, auxiliary_bank, auxiliary_rows, representative,
                             selected, metadata, model, original)


class _ExternalContext:
    def __init__(self, bundle, texts, class_ids, device):
        if len(texts) != len(class_ids):
            raise ValueError("external texts and class IDs must have the same length")
        keys = [(int(class_id), text) for class_id, text in zip(class_ids, texts)]
        missing = [key for key in keys if key not in bundle.auxiliary_rows]
        if missing:
            raise ValueError(f"external request is not in the frozen selected_prompts: {missing!r}")
        self.expected_ids = torch.tensor([bundle.representative_prompt[c] for c, _ in keys],
                                         dtype=torch.long, device=device)
        self.row_ids = torch.tensor([bundle.auxiliary_rows[key] for key in keys],
                                    dtype=torch.long, device=bundle.auxiliary_bank.tokens.device)
        self.bank = bundle.auxiliary_bank

    def __call__(self, prompt_ids):
        if prompt_ids.dtype != torch.long or prompt_ids.shape != self.expected_ids.shape:
            raise ValueError("external encoder used unexpected representative prompt IDs")
        if not torch.equal(prompt_ids, self.expected_ids.to(prompt_ids.device)):
            raise ValueError("external encoder used unexpected representative prompt IDs")
        return self.bank(self.row_ids)


@contextmanager
def use_role_context(generator, bundle: RoleContextBundle | None = None, *, enabled: bool = True):
    """Temporarily route A and actual (class, text) Q calls through new banks.

    Disabled is an exact pass-through and does not even access the generator.
    Enabled calls the saved original _encode_external, preserving all frozen
    SAM3 encoding, dtype/autocast and image-state behavior.  Both monkey patches
    are restored on normal exit and exceptions.  Use in one inference stream:
    like the frozen generator's mutable image state, this is not thread-safe.
    """
    if not enabled:
        yield None
        return
    if bundle is None:
        raise ValueError("enabled role context requires a prebuilt RoleContextBundle")
    model = generator.model
    if model is not bundle.model or model.context is not bundle.original_context:
        raise ValueError("bundle/model mismatch or an already-installed context override")
    selected = _snapshot_selected(generator.selected_prompts, set(bundle.representative_prompt))
    if selected != bundle.selected_prompts:
        raise ValueError("selected_prompts changed after building the role context")
    if dict(generator.representative_prompt) != bundle.representative_prompt:
        raise ValueError("generator representative prompt IDs differ from the actual vocabulary")
    original_context = model.context
    original_encoder = generator._encode_external
    had_instance_encoder = "_encode_external" in vars(generator)
    original_instance_encoder = vars(generator).get("_encode_external")

    @wraps(original_encoder)
    def encode_external(state, texts, class_ids):
        q_context = _ExternalContext(bundle, texts, class_ids, model.device)
        previous = model.context
        model.context = q_context
        try:
            return original_encoder(state, texts, class_ids)
        finally:
            model.context = previous

    try:
        model.context = bundle.anchor_bank
        generator._encode_external = encode_external
        yield bundle
    finally:
        model.context = original_context
        if had_instance_encoder:
            generator._encode_external = original_instance_encoder
        else:
            del generator._encode_external
