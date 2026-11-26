"""Freeze paired prompt-control choices from the verified Stage10 text-only cache."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


DATASETS = ("voc21", "context60", "coco_object", "voc20", "context59", "coco_stuff164k", "city_scapes", "ade20k")
SCHEMA = "AWM_PAPER_PROMPT_CHOICES_K4_V1"
RANDOM_SEEDS = (20261105, 20261106, 20261107)
ROBUST_RANKS = {"robust_safe_13": (1, 3), "robust_safe_23": (2, 3), "robust_safe_34": (3, 4)}
MATCHED = ("hard_sdg_top2", "text_top2", *(f"random_{seed}" for seed in RANDOM_SEEDS), *ROBUST_RANKS)
METHODS = (*MATCHED, "safe_k1", "safe_k3", "safe_k4")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(doc):
    packed = json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def alias_key(text):
    return " ".join(text.strip().casefold().split())


def random_pair(safe_ranked, dataset, class_id, seed):
    # Draw an unordered pair reproducibly, then retain the common cosine slot order.
    draw = set(sorted(safe_ranked, key=lambda slot: hashlib.sha256(
        f"awm-paper-prompt-choice-v1/{seed}/{dataset}/{class_id}/{slot}".encode("ascii")
    ).digest())[:2])
    return [slot for slot in safe_ranked if slot in draw]


def build(source, bundle):
    """Use the existing exact token-mean hard-SDG artifacts. No model is built."""
    import numpy as np
    import torch
    import torch.nn.functional as functional

    source, bundle = Path(source), Path(bundle)
    d0_path = source / "texts/D0.json"
    d0 = read_json(d0_path)
    d0_payload = {key: d0[key] for key in ("schema", "variant", "strategy", "datasets", "generation")}
    if (d0["schema"] != "DESCRIPTION_CORPUS_V1" or d0["variant"] != "D0"
            or tuple(d0["datasets"]) != DATASETS or d0["generation"]["contains_images_or_gt"] is not False
            or d0["content_sha256"] != identity(d0_payload)):
        raise ValueError("Original D0 corpus identity changed")
    ref_index_path = source / "selection_reference/index.json"
    ref_index = read_json(ref_index_path)
    datasets = {}
    for dataset, d0_rows in d0["datasets"].items():
        native_path = bundle / f"manifests/selected_prompts/{dataset}.json"
        candidate_path = bundle / f"manifests/conceptbank_candidates/cls_{dataset.replace('164k', '')}.txt"
        native = read_json(native_path)
        ref_path = source / f"selection_reference/{dataset}.npz"
        index = ref_index[dataset]
        if (native["protocol"] != "stage10_frozen_text_only_hard_sdg_top2" or native["dataset"] != dataset
                or native["max_auxiliaries"] != 2 or native["delta"] != 0 or native["use_sdg"] is not True
                or len(native["classes"]) != len(d0_rows)
                or native["concept_candidate_sha256"] != sha256(candidate_path)
                or native["frozen_text_cache_sha256"] != index["source_sha256"]
                or index["reference_sha256"] != sha256(ref_path)
                or index["source_matches_formal_manifest"] is not True
                or index["contains_model_weights"] is not False or index["contains_images_or_gt"] is not False):
            raise ValueError(f"Frozen prompt provenance mismatch: {dataset}")
        with np.load(ref_path, allow_pickle=False) as ref:
            embedding, valid, safe = (ref[k] for k in ("semantic_embeddings", "valid_mask", "safe_mask"))
        expected_shape = (len(d0_rows), native["max_concepts_per_class"])
        if (embedding.dtype != np.float16 or embedding.shape != (*expected_shape, 1024)
                or not np.isfinite(embedding).all() or valid.shape != expected_shape or safe.shape != expected_shape
                or valid.dtype != bool or safe.dtype != bool or (safe & ~valid).any() or safe[:, 0].any()):
            raise ValueError(f"Invalid semantic cache: {dataset}")
        # Same stored-half -> float32 -> L2-normalize -> own cosine as the formal Top2.
        unit = functional.normalize(torch.from_numpy(embedding).float(), dim=-1)
        rank = torch.einsum("cmd,cd->cm", unit, unit[:, 0]).tolist()

        rows, changed, frozen_counts = [], Counter(), Counter()
        safe_three, safe_four = 0, 0
        for cid, (d0_row, official) in enumerate(zip(d0_rows, native["classes"], strict=True)):
            prompts = [d0_row["class_name"], *d0_row["candidates"]]
            if (prompts != d0_row["original_effective_pool"] or len(prompts) > expected_shape[1]
                    or d0_row["class_id"] != cid or official["class_id"] != cid
                    or official["class_name"] != prompts[0]
                    or valid[cid].tolist() != [True] * len(prompts) + [False] * (expected_shape[1] - len(prompts))):
                raise ValueError(f"Pool alignment changed: {dataset}/{cid}")
            aliases = {alias_key(text) for text in d0_row["anchor_aliases"]}
            eligible = [slot for slot in range(1, len(prompts)) if alias_key(prompts[slot]) not in aliases]
            ranked = sorted(eligible, key=lambda slot: (-rank[cid][slot], slot))
            safe_ranked = [slot for slot in ranked if safe[cid, slot]]
            frozen = safe_ranked[:2]
            if (frozen != official["selected_concept_ids"] or frozen != d0_row["original_selected_ids"]
                    or [prompts[i] for i in frozen] != official["selected_prompts"]
                    or official["selected_prompts"] != d0_row["original_selected"]):
                raise ValueError(f"Cannot reproduce formal hard-SDG Top2: {dataset}/{cid}")
            frozen_counts[len(frozen)] += 1
            safe_three += len(safe_ranked) >= 3
            safe_four += len(safe_ranked) >= 4
            chosen = {"hard_sdg_top2": frozen, "text_top2": ranked[:2] if len(frozen) == 2 else frozen}
            for seed in RANDOM_SEEDS:
                chosen[f"random_{seed}"] = random_pair(safe_ranked, dataset, cid, seed) if len(frozen) == 2 else frozen
            for key, ranks in ROBUST_RANKS.items():
                chosen[key] = [safe_ranked[i - 1] for i in ranks] if len(safe_ranked) >= max(ranks) else frozen
            chosen.update(safe_k1=safe_ranked[:1], safe_k3=safe_ranked[:3], safe_k4=safe_ranked[:4])
            for key, selected in chosen.items():
                changed[key] += set(selected) != set(frozen)
            rows.append(dict(class_id=cid, class_name=prompts[0], prompts=prompts, eligible_slots=eligible,
                             cosine_ranked_slots=ranked, safe_ranked_slots=safe_ranked, selections=chosen))
        datasets[dataset] = dict(native_selected_sha256=sha256(native_path),
            concept_candidate_sha256=native["concept_candidate_sha256"],
            frozen_text_cache_sha256=index["source_sha256"], selection_reference_sha256=index["reference_sha256"],
            classes=rows, frozen_aux_count={str(i): frozen_counts[i] for i in range(3)},
            safe_at_least_three=safe_three, safe_at_least_four=safe_four, changed_set_count=dict(changed))

    doc = dict(schema=SCHEMA, random_seeds=list(RANDOM_SEEDS), methods=list(METHODS),
        robustness_safe_ranks={k: list(v) for k, v in ROBUST_RANKS.items()}, d0_sha256=sha256(d0_path),
        d0_content_sha256=d0["content_sha256"], selection_reference_index_sha256=sha256(ref_index_path),
        same_safe_pool_selection="hard_sdg_top2 and random seeds draw from identical safe-ranked pools; pairs keep cosine order",
        text_only_selection="text_top2 is a separate hard-SDG gate-off control: own-class token-mean cosine before the safety filter",
        matched_auxiliary_count_policy="Only frozen two-auxiliary classes vary. Frozen zero/one classes keep original rows.",
        robustness_policy="Three predefined pairs among exact safe cosine ranks. Insufficient safe ranks keep original rows.",
        text_units="Original ConceptBank literal slots; unchanged native SAM3 decoder canonicalization may merge slots.",
        datasets=datasets)
    return dict(**doc, content_sha256=identity(doc))


def load_plans(path, dataset, bundle_root, names=None):
    """Validate frozen identities and return method -> class ID -> prompt list."""
    doc = read_json(path)
    digest = doc.pop("content_sha256")
    if (doc["schema"] != SCHEMA or digest != identity(doc)
            or tuple(doc["methods"]) != METHODS or tuple(doc["random_seeds"]) != RANDOM_SEEDS):
        raise ValueError("Prompt ablation manifest identity changed")
    data = doc["datasets"][dataset]
    native_path = Path(bundle_root) / f"manifests/selected_prompts/{dataset}.json"
    if sha256(native_path) != data["native_selected_sha256"]:
        raise ValueError(f"Installed formal selected-prompt file differs: {dataset}")
    official = read_json(native_path)["classes"]
    if names is not None and [r["class_name"] for r in official] != list(names):
        raise ValueError(f"Runtime class order differs from prompt ablation: {dataset}")

    plans = {key: {} for key in METHODS}
    for cid, (row, frozen) in enumerate(zip(data["classes"], official, strict=True)):
        if cid != row["class_id"] or row["class_name"] != frozen["class_name"]:
            raise ValueError(f"Ablation class order differs: {dataset}/{cid}")
        choices = row["selections"]
        if set(choices) != set(METHODS):
            raise ValueError(f"Ablation methods differ: {dataset}/{cid}")
        safe_ranked = row["safe_ranked_slots"]
        eligible = set(row["eligible_slots"])
        ranked = row["cosine_ranked_slots"]
        if (len(safe_ranked) != len(set(safe_ranked)) or len(ranked) != len(eligible) or set(ranked) != eligible
                or [slot for slot in ranked if slot in set(safe_ranked)] != safe_ranked):
            raise ValueError(f"Candidate pools are misaligned: {dataset}/{cid}")
        for key, slots in choices.items():
            pool = eligible if key == "text_top2" else set(safe_ranked)
            if len(slots) != len(set(slots)) or not set(slots).issubset(pool):
                raise ValueError(f"Invalid auxiliary slot: {dataset}/{cid}/{key}")
            plans[key][cid] = [row["prompts"][slot] for slot in slots]
        baseline = frozen["selected_prompts"]
        if (plans["hard_sdg_top2"][cid] != baseline or plans["safe_k1"][cid] != baseline[:1]
                or plans["safe_k3"][cid][:len(baseline)] != baseline or len(plans["safe_k3"][cid]) > 3
                or plans["safe_k4"][cid] != [row["prompts"][i] for i in safe_ranked[:4]]
                or choices["hard_sdg_top2"] != safe_ranked[:2]
                or choices["text_top2"] != (ranked[:2] if len(baseline) == 2 else safe_ranked[:2])
                or (len(baseline) == 2 and any(choices[f"random_{seed}"] != random_pair(safe_ranked, dataset, cid, seed)
                                                for seed in RANDOM_SEEDS))
                or any(len(plans[key][cid]) != len(baseline) for key in MATCHED)
                or (len(baseline) < 2 and any(plans[key][cid] != baseline for key in MATCHED))):
            raise ValueError(f"Matched-budget contract differs: {dataset}/{cid}")
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifests", type=Path, required=True)
    parser.add_argument("--frozen-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.source_manifests, args.frozen_bundle)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    for dataset in DATASETS:
        load_plans(args.output, dataset, args.frozen_bundle)
        print(dataset, result["datasets"][dataset]["frozen_aux_count"], result["datasets"][dataset]["changed_set_count"])


if __name__ == "__main__":
    main()
