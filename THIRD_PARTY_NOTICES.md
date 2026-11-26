# Third-party notices

- The source-pinned ActiveSAM snapshot is at commit `f6625510e8ed06cbe9750f42c57b11741b65bc7d`. Its MIT license accompanies the snapshot. [ActiveSAM](https://github.com/VILA-Lab/ActiveSAM)
- SAM3 code and its tokenizer assets retain their bundled [SAM License](third_party/frozen/portable_project/server_experiments/activesam_v2_abcd/vendor/activesam_v2/sam3/LICENSE). Obtain the checkpoint separately under the upstream terms.
- The archived TGV numerical sources retain their [upstream notices](third_party/frozen/efficiency_vendor/fgs_tgv_20261024/algorithms/fgs_tgv_20261024/LICENSE_TGV_UPSTREAM.txt). FGS uses OpenCV contrib.
- The baseline timing adapters fetch source-pinned external CASS and SegEarth-OV3 checkouts when requested. The repository contains the adapters. [CASS](https://github.com/MICV-yonsei/CASS), [SegEarth-OV3](https://github.com/earth-insights/SegEarth-OV-3)
- Frozen prompt assets follow the class vocabularies and description-selection protocol cited by the paper. See `configs/prompts/` and the vendored vocabulary manifests.
