# Experiment reproduction

All accuracy profiles accept the same `preflight`, `prepare`, `smoke`, `run`, `status`, and `evaluate` stages. Use the same configuration, scope and output directory during a run. To resume after a worker exit, repeat `run`. Verified completed predictions are reused. `status --deep` verifies their stored hashes. Stage and worker logs are available under the selected output directory.

## Component ablation

Use profile `ablation` and scope `full8` to register all eight datasets. Replace `full8` with `top4` for the original first group, or `remaining4` for its complementary group. For the selected paper table, keep the VOC21, ADE20K, COCO-Object and Context60 rows from `evaluation/per_dataset.csv` and average those four datasets equally.

| Variant | SPE | AWM | GVRR | EPG |
| --- | --- | --- | --- | --- |
| M0, SAM3 OVSS adaptation | Off | Off | Off | Off |
| M1, SPE | On | Off | Off | On |
| M2, AWM | Off | K=3 | Off | On |
| M3, SPE + AWM | On | K=3 | Off | On |
| M4, full DLPF | On | K=3 | On | On |

Use M3−M2 for SPE, M3−M1 for AWM, and M4−M3 for GVRR. M0 comparisons also span the category-screening route. The published table uses reported SAM3 values for VOC21 and ADE20K. The local M0 route permits a separate, strictly paired comparison on all eight tasks.

```bash
python reproduce.py ablation prepare  --config configs/paths.local.json --output runs/ablation --scope full8
python reproduce.py ablation smoke    --config configs/paths.local.json --output runs/ablation --scope full8 --confirm-inference
python reproduce.py ablation run      --config configs/paths.local.json --output runs/ablation --scope full8 --confirm-inference
python reproduce.py ablation evaluate --config configs/paths.local.json --output runs/ablation --scope full8
```

## Sensitivity

Use profile `sensitivity` in the same four commands and a separate output directory. The K=0…4 rows keep the existing K3 context tokens for the original prompts. K=3 uses anchor weight 0.50 for classes with three auxiliaries. The 0.25 and 0.75 rows change that weight with K fixed, keeping the frozen fallbacks for classes with fewer auxiliaries. All variants use complete GVRR. Outputs include cumulative confusion matrices, per-class results and per-image pixel correction counts.

## Baseline timing and memory

Use profile `efficiency` after generating the `full8` registration in the main run. The timing cohort reuses the RGB identities from that registration. The four adapters cover CASS, SegEarth-OV3, local full-vocabulary SAM3, and ActiveSAM-v2. ActiveSAM defaults to official signatures. Supply `--signature-root` for an existing, separately calibrated reference when matching the paper's 8k reproduction. Consult the source tool's `--help` for method subsets and offline asset paths.

```bash
python reproduce.py efficiency assets --output runs/efficiency
python reproduce.py efficiency verify --output runs/efficiency --registration runs/full8/full8/registration.json --checkpoint /absolute/path/to/weights/sam3.pt
python reproduce.py efficiency smoke --output runs/efficiency --registration runs/full8/full8/registration.json --checkpoint /absolute/path/to/weights/sam3.pt --gpus 0
python reproduce.py efficiency run --output runs/efficiency --registration runs/full8/full8/registration.json --checkpoint /absolute/path/to/weights/sam3.pt --gpus 0 --authorize-full8
python reproduce.py efficiency report --output runs/efficiency
```

Pass absolute paths or repository-relative paths to the launcher. Wrapper-controlled inputs are resolved before dispatch. Timing includes RGB decode through CPU label output with CUDA synchronization. Retain separate process initialization and warmup results. The DLPF accuracy worker records method-stage times and peak memory in the prediction receipts. Compare only measurements with matching timing boundaries and hardware.

## Qualitative comparison

`experiments/qualitative/plot_dataset_grid.py` lays out benchmark images as columns and methods as rows. It takes pre-rendered comparison boards with the original RGB, SAM3, ActiveSAM, DLPF and GT panels in that order. Use `--board-dir` for the reference cases and `--coco-board` for the fourth panel. `--help` lists the optional crop and font inputs. The render writes a PNG and a JSON file of the panel and crop identities.
