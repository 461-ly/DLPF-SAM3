from __future__ import annotations

import json
from pathlib import Path
import time
import torch

from .constants import BACKGROUND_LABEL, EXPECTED_COUNTS, OFFICIAL_SIGNATURES
from .metrics import accuracy, confusion_matrix, miou
from .model_factory import build_model
from .official import import_official
from .prompt_manifest import load_selected_prompts
from .resume import atomic_json, atomic_torch
from .v2_adapter import V2ABCDScoreGenerator


def _signature_path(output_root: Path, signature_root: Path, row: str, dataset: str, smoke: bool = False) -> Path:
    folder = {"B": "B_v2_2k", "C": "C_v2_awm_2k", "D": "D_v2_awm_fasc_2k"}[row]
    base = output_root / "smoke/calibration" if smoke else signature_root
    return base / folder / f"{dataset}.npz"


def _load_decoder(ecd_module, signatures_module, path: Path, names: list[str], cfg, generated: bool):
    signatures = signatures_module.Signatures.load(path)
    if signatures.R_a.shape != (len(names), len(names)):
        raise RuntimeError(f"signature shape mismatch: {path}")
    if generated and signatures.meta.get("class_order") != names:
        raise RuntimeError(f"generated signature class order mismatch: {path}")
    return ecd_module.ExclusiveConceptDecoder(signatures, cfg.model.sigma,
        cfg.model.get("background_label"), cfg.model.background_offset, device="cuda")


def run_eval_dataset(bundle_root: Path, dataset: str, paths: dict, experiment: dict,
                     *, smoke: bool = False) -> dict:
    vendor, _, signatures_module, ecd_module = import_official(bundle_root)
    model, cfg, names = build_model(bundle_root, dataset, paths["sam3_checkpoint"])
    from mmseg.registry import DATASETS
    dataset_cfg = cfg.test_dataloader.dataset.copy()
    dataset_cfg.data_root = str(Path(paths["data"][dataset]).resolve())
    evaluation = DATASETS.build(dataset_cfg)
    actual_count = len(evaluation)
    if not smoke and actual_count != EXPECTED_COUNTS[dataset]:
        raise RuntimeError(f"{dataset}: image count {actual_count} != expected {EXPECTED_COUNTS[dataset]}")
    compatibility = json.loads((bundle_root / experiment["fasc"]["compatibility_manifest"]).read_text())
    d_enabled = bool(experiment["rows"]["D"]["enabled"] and compatibility["compatible"])
    selected = load_selected_prompts(bundle_root / "manifests/selected_prompts" / f"{dataset}.json", names)
    generator = V2ABCDScoreGenerator(model, selected, fasc_enabled=d_enabled,
                                     background_label=BACKGROUND_LABEL.get(dataset))
    output_root = Path(paths["output_root"])
    signature_root = Path(paths["signature_root"])
    decoders = {
        "A": _load_decoder(ecd_module, signatures_module,
             vendor / "signatures" / OFFICIAL_SIGNATURES[dataset], names, cfg, False),
        "B": _load_decoder(ecd_module, signatures_module, _signature_path(output_root, signature_root, "B", dataset, smoke), names, cfg, True),
        "C": _load_decoder(ecd_module, signatures_module, _signature_path(output_root, signature_root, "C", dataset, smoke), names, cfg, True),
    }
    if d_enabled:
        decoders["D"] = _load_decoder(ecd_module, signatures_module,
             _signature_path(output_root, signature_root, "D", dataset, smoke), names, cfg, True)
    root = output_root / ("smoke/eval" if smoke else "eval") / dataset
    root.mkdir(parents=True, exist_ok=True); state_path = root / "partial.pt"
    if not smoke and (root / "results.json").is_file() and not state_path.is_file():
        raise RuntimeError(f"formal result exists without resume state for {dataset}; use --fresh explicitly")
    state = {"processed": [], "confusion": {row: torch.zeros(model.num_classes, model.num_classes,
             dtype=torch.int64) for row in decoders}, "runtime": []}
    if state_path.is_file() and not smoke:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if sorted(state["confusion"]) != sorted(decoders): raise RuntimeError("resume row-set mismatch")
    done = set(int(x) for x in state["processed"]); indices = [0] if smoke else range(actual_count)
    for index in indices:
        if index in done: continue
        sample = evaluation[index]; data_sample = sample["data_samples"]
        meta = data_sample.metainfo; gt = data_sample.gt_sem_seg.data.squeeze().long()
        image = model.load_image(meta["img_path"]); shape = tuple(meta["ori_shape"])
        if tuple(gt.shape) != shape: raise RuntimeError(f"GT/original shape mismatch at {index}")
        torch.cuda.reset_peak_memory_stats(); started = time.perf_counter()
        scores = generator(image, shape)
        row_scores = {"A": scores.baseline, "B": scores.baseline, "C": scores.awm}
        if d_enabled: row_scores["D"] = scores.awm_fasc
        ecd_ms = {}
        for row, decoder in decoders.items():
            torch.cuda.synchronize(); ecd_started = time.perf_counter()
            pred = decoder(row_scores[row], scores.presence, scores.active).cpu()
            torch.cuda.synchronize(); ecd_ms[row] = (time.perf_counter() - ecd_started) * 1000.0
            if pred.shape != gt.shape or not torch.isfinite(row_scores[row]).all():
                raise RuntimeError(f"{dataset} image {index}: invalid row {row}")
            state["confusion"][row] += confusion_matrix(gt, pred, model.num_classes)
        state["processed"].append(index); done.add(index)
        state["runtime"].append({**scores.runtime, "ecd_ms": ecd_ms,
                                 "total_ms": (time.perf_counter()-started)*1000,
                                 "peak_vram_bytes": int(torch.cuda.max_memory_allocated())})
        if not smoke and len(done) % 10 == 0: atomic_torch(state_path, state)
        print(f"{dataset}: {len(done)}/{actual_count}")
    atomic_torch(state_path, state)
    rows = {row: {"mIoU": miou(matrix), "aAcc": accuracy(matrix)} for row, matrix in state["confusion"].items()}
    summary = {"dataset": dataset, "images": len(done), "expected_images": actual_count,
               "rows": rows, "D_status": "ENABLED" if d_enabled else "BLOCKED",
               "runtime": state["runtime"]}
    atomic_json(root / "results.json", summary)
    return summary
