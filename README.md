# DLPF for SAM3-Based Open-Vocabulary Semantic Segmentation

Implementation of **From Textual to Spatial: Dual-Level Prompt Fusion for SAM3-Based Open-Vocabulary Semantic Segmentation**.

DLPF combines Semantic Prompt Enrichment (SPE), Anchor-Weighted Multi-Prompt Fusion (AWM), and Guided Variational Response Refinement (GVRR). The main configuration freezes SAM3, uses up to three auxiliary prompts per concept, and applies FGS plus joint multichannel TGV before label assignment.

## Code layout

| Path | Contents |
| --- | --- |
| `dlpf/spe/` | Frozen prompt selection and per-prompt semantic contexts |
| `dlpf/awm/` | SAM3 shared image state, auxiliary response decoding, and anchor fusion |
| `dlpf/gvrr/` | Source-checked FGS and TGV adapter |
| `dlpf/inference/` | Shared inference for module ablations and the SAM3 OVSS baseline |
| `dlpf/runtime/` | CUDA startup, dataset workers, progress reporting, and restart controls |
| `experiments/` | Main Full8 evaluation, component ablation, sensitivity, and baseline efficiency |
| `configs/` | Dataset paths template, frozen prompt selections, and input/source manifests |
| `third_party/frozen/` | Source-pinned ActiveSAM, SAM3, and numerical solver dependencies |
| `reproduce.py` | Common command-line entry point |

The launcher assembles the required sources in the chosen output directory. It verifies source hashes and keeps the paths stable for prediction receipts and resume. The repository stores frozen prompt text and tokenizer assets. Supply datasets, SAM3 weights, and any optional baseline weights separately.

## Run the main result

Use Linux, Python 3.12, PyTorch 2.8.0 with CUDA 12.8, and OpenCV contrib 4.13.0. Dataset layout, checkpoint identity and environment instructions are in the [setup guide](docs/setup.md). Create a local configuration from `configs/paths.example.json` and fill in the absolute paths.

```bash
python reproduce.py verify
python reproduce.py full8 preflight --config configs/paths.local.json --output runs/full8
python reproduce.py full8 prepare   --config configs/paths.local.json --output runs/full8
python reproduce.py full8 smoke     --config configs/paths.local.json --output runs/full8 --confirm-inference
python reproduce.py full8 run       --config configs/paths.local.json --output runs/full8 --confirm-inference
python reproduce.py full8 evaluate  --config configs/paths.local.json --output runs/full8
```

Evaluation writes `runs/full8/full8/evaluation/`. It computes class IoU from accumulated confusion matrices and averages the eight task scores equally. The paper's reported DLPF result is 65.73% Macro-8 mIoU over 25,608 image tasks.

Use `python reproduce.py test` for the CPU checks. See [experiment reproduction](docs/experiments.md) for the four-dataset paper ablation, AWM sensitivity, efficiency benchmarks, and restart commands. See [third-party notices](THIRD_PARTY_NOTICES.md) for source licenses.
