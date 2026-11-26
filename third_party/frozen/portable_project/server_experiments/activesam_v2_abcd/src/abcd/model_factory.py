from __future__ import annotations

from pathlib import Path

from .official import import_official


def class_names(vocabulary: str | Path) -> list[str]:
    rows = []
    for line in Path(vocabulary).read_text(encoding="utf-8-sig").splitlines():
        if line.strip(): rows.append(line.split(",", 1)[0].strip())
    return rows


def build_model(bundle_root: str | Path, dataset: str, checkpoint: str | Path):
    vendor, _, _, _ = import_official(bundle_root)
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmseg.registry import MODELS
    init_default_scope("mmseg")
    config_path = vendor / "configs" / f"cfg_{dataset}.py"
    cfg = Config.fromfile(config_path)
    cfg.model.vocabulary = str((vendor / "configs" / Path(cfg.model.vocabulary).name).resolve())
    cfg.model.sam3_checkpoint = str(Path(checkpoint).resolve())
    cfg.model.signatures = None
    model = MODELS.build(cfg.model).eval()
    for parameter in model.parameters(): parameter.requires_grad_(False)
    return model, cfg, class_names(cfg.model.vocabulary)
