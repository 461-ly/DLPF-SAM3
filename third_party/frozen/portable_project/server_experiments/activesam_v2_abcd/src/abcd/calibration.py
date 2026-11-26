from __future__ import annotations

import json
from pathlib import Path
import time
import torch
from PIL import Image

from .constants import BACKGROUND_LABEL
from .gt_guard import forbid_calibration_gt_access
from .manifest import load_manifest, sha256_file
from .model_factory import build_model
from .official import import_official
from .prompt_manifest import load_selected_prompts
from .resume import atomic_json, atomic_torch
from .signature_state import dump_estimator, restore_estimator
from .v2_adapter import V2ABCDScoreGenerator


def _make_estimators(SignatureEstimator, classes: int, config: dict, device: str, d_enabled: bool):
    kwargs = dict(num_classes=classes, core_high=config["core_high"], core_low=config["core_low"],
                  min_pixels=config["min_pixels"], device=device)
    rows = {"B": SignatureEstimator(**kwargs), "C": SignatureEstimator(**kwargs)}
    if d_enabled: rows["D"] = SignatureEstimator(**kwargs)
    return rows


def run_calibration_dataset(bundle_root: Path, dataset: str, paths: dict, experiment: dict,
                            *, smoke: bool = False) -> dict:
    vendor, _, signatures_module, _ = import_official(bundle_root)
    model, cfg, names = build_model(bundle_root, dataset, paths["sam3_checkpoint"])
    prompt_file = bundle_root / "manifests" / "selected_prompts" / f"{dataset}.json"
    selected = load_selected_prompts(prompt_file, names)
    compatibility = json.loads((bundle_root / experiment["fasc"]["compatibility_manifest"]).read_text())
    d_enabled = bool(experiment["rows"]["D"]["enabled"] and compatibility["compatible"])
    generator = V2ABCDScoreGenerator(model, selected, fasc_enabled=d_enabled,
                                     background_label=BACKGROUND_LABEL.get(dataset))
    manifest = bundle_root / "manifests" / "calibration_coco2k.txt"
    images = load_manifest(paths["data"]["coco_train2017"], manifest)
    if smoke: images = images[:1]
    calibration = cfg.calibration
    estimators = _make_estimators(signatures_module.SignatureEstimator, model.num_classes,
                                  {"core_high": calibration.core_high, "core_low": calibration.core_low,
                                   "min_pixels": calibration.min_pixels}, str(model.device), d_enabled)
    root = (Path(paths["output_root"]) / "smoke/calibration") if smoke else Path(paths["signature_root"])
    state_path = root / "checkpoints" / f"{dataset}.pt"
    final_candidates = [root / "B_v2_2k" / f"{dataset}.npz",
                        root / "C_v2_awm_2k" / f"{dataset}.npz",
                        root / "D_v2_awm_fasc_2k" / f"{dataset}.npz"]
    if not smoke and any(path.exists() for path in final_candidates) and not state_path.is_file():
        raise RuntimeError(f"formal signatures exist without resume state for {dataset}; use --fresh explicitly")
    processed = []
    if state_path.is_file() and not smoke:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state["manifest_sha256"] != sha256_file(manifest): raise RuntimeError("resume manifest mismatch")
        processed = list(state["processed"])
        for row, estimator in estimators.items(): restore_estimator(estimator, state["estimators"][row])
    done = set(processed); checkpoint_interval = int(experiment["calibration"]["checkpoint_interval"])
    started = time.time()
    with forbid_calibration_gt_access(), torch.inference_mode():
        for index, image_path in enumerate(images):
            image_id = image_path.name
            if image_id in done: continue
            image = Image.open(image_path).convert("RGB")
            rows = generator(image, (image.height, image.width))
            estimators["B"].add(rows.baseline, rows.active)
            estimators["C"].add(rows.awm, rows.active)
            if d_enabled: estimators["D"].add(rows.awm_fasc, rows.active)
            processed.append(image_id); done.add(image_id)
            if not smoke and len(processed) % checkpoint_interval == 0:
                atomic_torch(state_path, {"manifest_sha256": sha256_file(manifest), "processed": processed,
                             "estimators": {k: dump_estimator(v) for k, v in estimators.items()}})
                elapsed = time.time() - started; rate = len(done) / max(elapsed, 1e-9)
                print(f"{dataset}: {len(done)}/2000, {rate:.3f} image/s, ETA {(2000-len(done))/max(rate,1e-9)/60:.1f} min")
    outputs = {}
    for row, estimator in estimators.items():
        meta = {"pool": "COCO train2017 RGB only; frozen shared 2k manifest; no labels",
                "manifest_sha256": sha256_file(manifest), "variant": row, "class_order": names,
                "vocabulary": str(Path(cfg.model.vocabulary).name)}
        signature = estimator.signatures(BACKGROUND_LABEL.get(dataset), meta=meta)
        target = root / f"{row}_{'v2_2k' if row == 'B' else 'v2_awm_2k' if row == 'C' else 'v2_awm_fasc_2k'}" / f"{dataset}.npz"
        target.parent.mkdir(parents=True, exist_ok=True); signature.save(target); outputs[row] = str(target)
    summary = {"dataset": dataset, "processed": len(processed), "manifest_sha256": sha256_file(manifest),
               "rows": outputs, "D_enabled": d_enabled, "gt_allowed": False}
    atomic_json(root / f"{dataset}_summary.json", summary)
    return summary
