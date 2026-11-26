"""Method adapters are loaded in separate processes to isolate their registries."""
import os
from pathlib import Path
import sys
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from specification import ACTIVE_VENDOR, BUNDLE, PROJECT, FROZEN, DINO_URL


def shared_setup(root):
    sys.path.insert(0, str(root))
    os.chdir(root)
    sys.path.insert(0, str(PROJECT))
    import mmcv_ops_compat
    mmcv_ops_compat.install()
    from mmseg.utils import register_all_modules
    register_all_modules(init_default_scope=True)


def upstream_config(root, dataset):
    from mmengine.config import Config
    file = root / "configs" / f"cfg_{dataset}.py"
    return Config.fromfile(str(file)), file


def pil_method(model):
    from mmseg.structures import SegDataSample

    def predict(row):
        sample = SegDataSample(metainfo=dict(img_path=row["rgb_path"], ori_shape=tuple(row["image_hw"])))
        result = model.predict(None, [sample])
        return result[0].pred_sem_seg.data
    return predict


def build_cass(job, torch):
    root = Path(job["source"])
    shared_setup(root)
    import cass_segmentor
    from mmcv.transforms import Compose
    cfg, config_path = upstream_config(root, job["dataset"])
    model_cfg = dict(cfg.model)
    model_cfg.pop("type")
    if model_cfg.get("clip_path") != "ViT-B/16" or model_cfg.get("dino_type") != "dino_vitb8" or model_cfg.get("scale_up"):
        raise RuntimeError("CASS_EXPECTED_OFFICIAL_CLIP_B16_DINO_B8")
    model_cfg.update(clip_path=job["clip"], dataset=str(config_path), pamr_steps=0)

    def load_dino(url, *args, **kwargs):
        if url != DINO_URL:
            raise RuntimeError(f"UNEXPECTED_DINO_CHECKPOINT:{url}")
        return torch.load(job["dino"], map_location="cpu", weights_only=True)

    torch.backends.cudnn.benchmark = bool(cfg.env_cfg.get("cudnn_benchmark", False))
    with torch.inference_mode(), patch.object(torch.hub, "load_state_dict_from_url", load_dino):
        # Runner normally moves the complete segmentor, including preprocessor buffers.
        model = cass_segmentor.CASS_segmentor(**model_cfg).to("cuda").eval()
    steps = [dict(step) for step in cfg.test_dataloader.dataset.pipeline if step["type"] != "LoadAnnotations"]
    pipeline = Compose(steps)

    def predict(row):
        packed = pipeline(dict(img_path=row["rgb_path"]))
        batch = dict(inputs=[packed["inputs"]], data_samples=[packed["data_samples"]])
        result = model.test_step(batch)
        return result[0].pred_sem_seg.data
    return predict, dict(config=str(config_path), model=model_cfg, pipeline=steps,
                         precision="CASS native CLIP and DINO precision", ECD=False)


def build_segearth(job, torch):
    root = Path(job["source"])
    shared_setup(root)
    import segearthov3_segmentor as upstream
    cfg, config_path = upstream_config(root, job["dataset"])
    model_cfg = dict(cfg.model)
    model_cfg.pop("type")
    original = upstream.build_sam3_image_model

    def build(*args, **kwargs):
        kwargs.update(checkpoint_path=job["checkpoint"], load_from_HF=False)
        return original(*args, **kwargs)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = bool(cfg.env_cfg.get("cudnn_benchmark", False))
    with torch.inference_mode(), patch.object(upstream, "build_sam3_image_model", build):
        model = upstream.SegEarthOV3Segmentation(**model_cfg).eval()
    return pil_method(model), dict(config=str(config_path), model=model_cfg,
                                   precision="Turing FP16 wrapper", ECD=False)


def build_active_family(job, torch, *, raw):
    # Insert the release's portable bundle first to preserve its paired baseline
    # and bounded execution helpers. Each process has its own MMSeg registry.
    shared_setup(ACTIVE_VENDOR)
    sys.path[:0] = [str(FROZEN), str(BUNDLE / "src"), str(BUNDLE)]
    import full8_common  # Adds the frozen runtime helper roots.
    from activesam import segmentor
    from mmseg.registry import MODELS
    from checkpoint_io import checkpoint_mmap
    from standalone_init import replacement_only_initialization
    cfg, config_path = upstream_config(ACTIVE_VENDOR, job["dataset"])
    model_cfg = dict(cfg.model)
    model_cfg["vocabulary"] = str(ACTIVE_VENDOR / "configs" / Path(model_cfg["vocabulary"]).name)
    model_cfg["sam3_checkpoint"] = job["checkpoint"]
    model_cfg["signatures"] = None if raw else job["signature"]
    if not raw:
        import nltk
        nltk.data.path.insert(0, job["nltk_data"])
    # Restore the frozen False TF32 setting after the SAM3 modules import.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    with ExitStack() as stack:
        stack.enter_context(checkpoint_mmap(job["checkpoint"], job["checkpoint_sha256"]))
        if raw:
            stack.enter_context(replacement_only_initialization(segmentor))
        model = MODELS.build(model_cfg).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if raw:
        from bounded_heads import scoped_bounded_heads
        from bounded_segmentation import scoped_bounded_segmentation
        from module_inference import raw_sam3
        background = 0 if job["dataset"] in {"voc21", "context60", "coco_object"} else None
        runtime = SimpleNamespace(model=model, torch=torch, names=range(model.num_classes), background=background,
                                  start_image=lambda: None)

        def predict(row):
            rgb = model.load_image(row["rgb_path"])
            with scoped_bounded_heads(model, query_chunk=8), scoped_bounded_segmentation(model, prompt_chunk=4):
                prediction, _ = raw_sam3(runtime, rgb)
            return prediction
    else:
        predict = pil_method(model)
    return predict, dict(config=str(config_path), model=model_cfg, precision="Turing FP16 wrapper",
        ECD=not raw, source_mode="full-vocabulary local SAM3 OVSS (M0)" if raw else "complete ActiveSAM-v2",
        EPG=not raw, bounded_raw=(dict(query_chunk=8,prompt_chunk=4) if raw else None))


def build_predictor(job, torch):
    method = job["method"]
    if method == "cass":
        return build_cass(job, torch)
    if method == "segearth":
        return build_segearth(job, torch)
    if method in ("sam3", "activesam"):
        return build_active_family(job, torch, raw=method == "sam3")
    raise ValueError(f"UNKNOWN_METHOD:{method}")
