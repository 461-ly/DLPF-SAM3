"""Shared-forward adapter over the unmodified vendored ActiveSAM-v2 model."""
from __future__ import annotations

from dataclasses import dataclass
import time
import torch
import torch.nn.functional as F

from .fasc_adapter import fasc_v1_score_tensor
from .fusion import fuse_per_class


@dataclass
class ScoreRows:
    baseline: torch.Tensor
    awm: torch.Tensor
    awm_fasc: torch.Tensor | None
    presence: torch.Tensor
    active: torch.Tensor
    score_provenance: dict
    runtime: dict


class V2ABCDScoreGenerator:
    """Produce B/C/D pre-ECD tensors with one full-resolution image encoding.

    The official v2 object is not patched. Its preview, admission, anchor
    decode, head fusion, CPE context, and cached processor state are reused.
    Auxiliary prompts are never sent to preview/EPG and never alter active or
    ECD priors. They are decoded against the same cached image state.
    """

    def __init__(self, model, selected_prompts: dict[int, list[str]], *, fasc_enabled: bool,
                 background_label: int | None):
        self.model = model
        self.selected_prompts = selected_prompts
        self.fasc_enabled = bool(fasc_enabled)
        self.background_label = background_label
        class_ids = [int(x) for x in model.class_of_prompt.detach().cpu().tolist()]
        self.representative_prompt = {}
        for prompt_id, class_id in enumerate(class_ids):
            self.representative_prompt.setdefault(class_id, prompt_id)
        if sorted(self.representative_prompt) != list(range(model.num_classes)):
            raise RuntimeError("v2 vocabulary has non-contiguous class IDs")
        if sorted(selected_prompts) != list(range(model.num_classes)):
            raise RuntimeError("auxiliary manifest class order mismatch")

    def _encode_external(self, state, texts: list[str], class_ids: list[int]):
        from activesam.sam3_utils import find_stage
        text = self.model.text_encoder(texts)
        prompt_ids = torch.tensor([self.representative_prompt[c] for c in class_ids],
                                  dtype=torch.long, device=self.model.device)
        tokens, mask = self.model.context(prompt_ids)
        features = text["language_features"]
        text["language_features"] = torch.cat([features, tokens.to(features.dtype)])
        text["language_mask"] = torch.cat([text["language_mask"], mask], dim=1)
        backbone_out = {**state["backbone_out"], **text}
        find = find_stage(len(texts), self.model.device)
        geometric = self.model.sam3._get_dummy_prompt(num_prompts=len(texts))
        prompt, prompt_mask, backbone_out = self.model.sam3._encode_prompt(
            backbone_out, find, geometric)
        backbone_out, encoder_out, _ = self.model.sam3._run_encoder(
            backbone_out, find, prompt, prompt_mask)
        return backbone_out, encoder_out, prompt, prompt_mask

    def _decode_external(self, state, specs: list[tuple[int, str]], size: tuple[int, int]):
        class_ids = [class_id for class_id, _ in specs]
        texts = [text for _, text in specs]
        backbone_out, encoder_out, prompt, prompt_mask = self._encode_external(state, texts, class_ids)
        out, hs = self.model.run_decoder(encoder_out, prompt, prompt_mask)
        ids = torch.zeros(len(specs), dtype=torch.long, device=self.model.device)
        self.model.sam3._run_segmentation_heads(
            out=out, backbone_out=backbone_out, img_ids=ids,
            vis_feat_sizes=encoder_out["vis_feat_sizes"],
            encoder_hidden_states=encoder_out["encoder_hidden_states"],
            prompt=prompt, prompt_mask=prompt_mask, hs=hs)
        presence = out["presence_logit_dec"].sigmoid().flatten().float()
        instance_scores = out["pred_logits"].sigmoid().squeeze(-1).float() * presence[:, None]
        result = []
        for i, (class_id, text) in enumerate(specs):
            raw_map = self.model.fuse_heads(out["semantic_seg"][i, 0], out["pred_masks"][i],
                                            instance_scores[i], size)
            result.append((class_id, text, raw_map * presence[i], float(presence[i])))
        return result

    @torch.inference_mode()
    def __call__(self, image, output_shape: tuple[int, int]) -> ScoreRows:
        started = time.perf_counter(); width, height = image.size
        num_prompts = len(self.model.prompts)
        prompt_maps = torch.zeros(num_prompts, height, width, device=self.model.device)
        prompt_presence = torch.zeros(num_prompts, device=self.model.device)
        device_type = self.model.device.type
        with torch.autocast(device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
            admitted = self.model.admit(self.model.preview(image)) if self.model.tau > 0 else torch.arange(
                num_prompts, device=self.model.device)
            state = self.model.processor.set_image(image)
            encoder_calls = 1
            anchor_decoder_calls = 0
            for prompt_ids in admitted.split(self.model.bucket_size):
                self.model.decode_prompts(state, prompt_ids, prompt_maps, prompt_presence)
                anchor_decoder_calls += 1
            weighted = prompt_maps * prompt_presence[:, None, None]
            baseline = self.model.max_over_aliases(weighted)
            presence = self.model.max_over_aliases(prompt_presence)
            active = self.model.class_of_prompt[admitted].unique()
            # Official class_maps exposes preview-admitted IDs to ECD even when
            # all aliases of a class are removed by the second full-resolution
            # EPG screen. Keep that official active tensor for every row, but
            # never let Q1/Q2 revive a class whose anchor branches produced no
            # full-resolution map.
            decoded_prompt = prompt_maps.flatten(1).amax(1) > 0
            aux_allowed = set(int(x) for x in self.model.class_of_prompt[decoded_prompt].unique().tolist())
            anchor_ms = (time.perf_counter() - started) * 1000.0
            aux_started = time.perf_counter()
            auxiliaries: dict[int, list[torch.Tensor]] = {int(c): [] for c in active.tolist()}
            q_decoder_calls = [0, 0]
            for slot in range(2):
                specs = [(int(class_id), self.selected_prompts[int(class_id)][slot])
                         for class_id in active.tolist()
                         if int(class_id) in aux_allowed
                         if len(self.selected_prompts[int(class_id)]) > slot]
                for start in range(0, len(specs), self.model.bucket_size):
                    batch = specs[start:start + self.model.bucket_size]
                    for class_id, _, score_map, _ in self._decode_external(state, batch, (height, width)):
                        auxiliaries[int(class_id)].append(score_map)
                    q_decoder_calls[slot] += 1
            awm = fuse_per_class(baseline, auxiliaries, active)
            aux_awm_ms = (time.perf_counter() - aux_started) * 1000.0

        feature = state["backbone_out"]["vision_features"].detach()
        while feature.ndim > 3 and feature.shape[0] == 1:
            feature = feature[0]
        awm_fasc = None
        fasc_started = time.perf_counter()
        if self.fasc_enabled:
            awm_fasc = fasc_v1_score_tensor(awm.float(), feature.half(), self.background_label).scores
        fasc_ms = (time.perf_counter() - fasc_started) * 1000.0 if self.fasc_enabled else 0.0
        if baseline.shape[-2:] != tuple(output_shape):
            baseline = F.interpolate(baseline[None], size=output_shape, mode="bilinear", align_corners=False)[0]
            awm = F.interpolate(awm[None], size=output_shape, mode="bilinear", align_corners=False)[0]
            if awm_fasc is not None:
                awm_fasc = F.interpolate(awm_fasc[None], size=output_shape, mode="bilinear", align_corners=False)[0]
        elapsed = (time.perf_counter() - started) * 1000.0
        return ScoreRows(
            baseline=baseline.float().clamp(0, 1), awm=awm.float().clamp(0, 1),
            awm_fasc=None if awm_fasc is None else awm_fasc.float().clamp(0, 1),
            presence=presence.float(), active=active,
            score_provenance={
                "anchor": "official v2 max-over-alias pre-ECD class map; official CPE; official full-resolution EPG; presence weighted",
                "auxiliary": "frozen hard-SDG Top2 text decoded with canonical-class v2 CPE context on shared image state; own presence weighted; no preview/EPG influence",
                "ecd_prior": "official anchor/CPE presence only",
                "active_set": "official v2 preview EPG only; shared by B/C/D",
                "auxiliary_epg_veto": "Q1/Q2 disabled for classes with no surviving anchor branch after full-resolution EPG",
                "fasc": "frozen Stage37 G_c score tensor before official ECD" if self.fasc_enabled else "disabled",
            },
            runtime={"image_encoder_calls": encoder_calls, "anchor_decoder_buckets": anchor_decoder_calls,
                     "q1_decoder_buckets": q_decoder_calls[0], "q2_decoder_buckets": q_decoder_calls[1],
                     "auxiliary_decoder_buckets": sum(q_decoder_calls), "anchor_path_ms": anchor_ms,
                     "auxiliary_and_awm_ms": aux_awm_ms, "fasc_ms": fasc_ms, "elapsed_ms": elapsed})
