"""Replace only existing valid hypernym slots with unweighted role text.

All original masks, neighbor tokens and masked-slot contents are retained.
Available same-class complementary texts replace valid hypernym slots in
their fixed role order.  Missing complements leave original tokens intact.
No training, GT, new model, softmax weighting, or newly valid slot is added.
"""
from contextlib import nullcontext
from copy import deepcopy

import torch

from role_context import ContextBank, RoleContextBundle, _json_hash, _tensor_hash
from role_context import build_role_context as _BASE_BUILD_ROLE_CONTEXT
from role_context import use_role_context


def _pool_text(encoder, text):
    from activesam.prompts import mean_token_embedding
    return mean_token_embedding(encoder([text])).float()[0]


@torch.inference_mode()
def build_slot_matched_context(model, selected_prompts, num_neighbors=2):
    """Return a RoleContextBundle usable by the unchanged use_role_context.

    The saved original builder reference prevents recursion if an experiment
    entry later patches role_context.build_role_context to this function.
    Its weighted output is discarded; only its verified role routing is used.
    """
    routed = _BASE_BUILD_ROLE_CONTEXT(model, selected_prompts,
                                      scope="replace_hypernyms", num_neighbors=num_neighbors)
    original = routed.original_context
    metadata = deepcopy(routed.metadata)
    records = metadata["rows"]
    original_rows = [row.get("prompt_id", row.get("representative_prompt_id")) for row in records]
    indices = torch.tensor(original_rows, dtype=torch.long, device=original.tokens.device)
    tokens = original.tokens.index_select(0, indices).clone()
    mask = original.mask.index_select(0, indices).clone()
    jobs = []
    for row_id, record in enumerate(records):
        eligible = [{"role": source["role"], "text": source["text"], "canonical": source["canonical"]}
                    for source in record["sources"]]
        valid_slots = ((~mask[row_id, num_neighbors:]).nonzero(as_tuple=True)[0]
                       + num_neighbors).detach().cpu().tolist()
        replacements = [{**source, "token_slot": slot, "projection_weight": 1.0}
                        for slot, source in zip(valid_slots, eligible)]
        record.update(sources=replacements, eligible_complements=eligible,
                      source_weights=[1.0] * len(replacements),
                      valid_tokens=int((~mask[row_id]).sum()),
                      complementary_valid_tokens=len(replacements),
                      preserved_original_hypernym_valid_tokens=len(valid_slots) - len(replacements),
                      preserved_neighbor_valid_tokens=int((~mask[row_id, :num_neighbors]).sum()))
        jobs.extend((row_id, item["token_slot"], item["text"]) for item in replacements)

    encoder = model.text_encoder
    original_cache = encoder.cache
    encoder.cache = {key: dict(value) for key, value in original_cache.items()}
    try:
        projection = model.sam3.backbone.language_backbone.resizer
        projected = {}
        for text in dict.fromkeys(text for _, _, text in jobs):
            autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                        if torch.device(model.device).type == "cuda" else nullcontext())
            with autocast:
                pooled = _pool_text(encoder, text)
            # Identical unweighted formula to original _hypernym_tokens.
            projected[text] = projection(pooled[None].to(projection.weight.dtype)).float()[0]
        for row_id, slot, text in jobs:
            tokens[row_id, slot] = projected[text]
    finally:
        encoder.cache = original_cache

    anchor_count = len(model.prompts)
    anchor = ContextBank(tokens[:anchor_count], mask[:anchor_count])
    auxiliary = ContextBank(tokens[anchor_count:], mask[anchor_count:])
    counts = (~mask).sum(dim=1).detach().cpu().tolist()
    metadata.update(
        protocol="frozen_slot_matched_unweighted_role_hypernyms_v1", scope="slot_matched_hypernyms",
        weighting="projection(mean_token_embedding(complementary text)); unit weight, no normalization",
        source_weights="1.0 for every replacement token; original fallback tokens unchanged",
        slot_order="valid original hypernym slots in increasing order paired with fixed complementary role order",
        fallback="retain original token when no distinct complementary text remains; never fill originally masked slots",
        comparison_note="original masks and valid-token counts exactly retained; only matched valid hypernym content changes",
        candidate_anchor_valid_tokens=counts[:anchor_count], candidate_auxiliary_valid_tokens=counts[anchor_count:],
        candidate_max_valid_tokens=max(counts, default=0),
        candidate_tokens_sha256=_tensor_hash(tokens), candidate_mask_sha256=_tensor_hash(mask),
        candidate_anchor_mask_sha256=_tensor_hash(anchor.mask),
        original_masks_exactly_preserved=bool(torch.equal(mask, original.mask.index_select(0, indices))),
        original_neighbor_tokens_exactly_preserved=bool(torch.equal(tokens[:, :num_neighbors], original.tokens.index_select(0, indices)[:, :num_neighbors])),
        source_text_sha256=_json_hash([{"role": row["role"], "class_id": row["class_id"], "text": row["text"],
                                      "sources": row["sources"], "eligible_complements": row["eligible_complements"]}
                                     for row in records]),
        replaced_hypernym_tokens=len(jobs), original_cache_restored=encoder.cache is original_cache,
    )
    return RoleContextBundle(anchor, auxiliary, routed.auxiliary_rows, routed.representative_prompt,
                             routed.selected_prompts, metadata, model, original)
