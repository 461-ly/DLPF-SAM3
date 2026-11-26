# ActiveSAM-v2 A/B/C/D main-table runner

Status: `CODE_READY_FOR_SERVER`. This directory is self-contained code and small
resources; it intentionally contains no dataset, SAM3 checkpoint, large cache,
or final benchmark result.

## Rows

| Row | Pre-ECD score | ECD signature |
|---|---|---|
| A | official v2 Anchor | official upstream ~9858-image signature |
| B | same exact score tensor as A | fresh shared-manifest 2k baseline signature |
| C | frozen Stage10 AWM | fresh shared-manifest 2k AWM signature |
| D | frozen Stage10 AWM + frozen Stage37 FASC-v1 score adapter | fresh shared-manifest 2k AWM+FASC signature |

All rows use unmodified official v2 ECD. Old MABC is absent. B/C/D share the
same active set, anchor presence prior, checkpoint, code, evaluation images,
ECD constants, and one 2k manifest. Q1/Q2 never enter preview selection and
cannot revive a class rejected by the full-resolution Anchor EPG screen.

The D adapter is enabled because its continuous score tensor reproduced the
frozen Stage37 pre-MABC hard winner on 192 cached images and 108,028,850 pixels
with zero mismatches. See `manifests/fasc_v1_compatibility.json`.

## 1. Copy to the server

Copy either this directory or the generated archive, then enter it:

```bash
cd /path/to/activesam_v2_abcd
```

No GitHub access is required. `vendor/activesam_v2` is the official upstream
snapshot at commit `f6625510e8ed06cbe9750f42c57b11741b65bc7d` and includes
the official signatures byte-for-byte.

## 2. Install the official environment

Follow `vendor/activesam_v2/README.md`. The upstream reference uses Python
3.12, PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128 and its pinned
`requirements.txt`. PyYAML and pytest are also needed for this runner.

## 3. Configure paths

```bash
cp configs/server_paths.example.yaml configs/server_paths.yaml
editor configs/server_paths.yaml
```

Fill every dataset root, the unlabeled COCO `train2017` RGB directory, SAM3
checkpoint, output, cache, and signature roots. Alternatively copy
`.env.example`, export its variables, and set `SERVER_PATHS_CONFIG` if using a
different YAML filename. No password belongs in either file.

## 4. Validate

The first command is:

```bash
bash validate_server.sh
```

It checks host/GPU/Python/Torch/CUDA, paths, checkpoint, official signatures,
imports, and FASC compatibility. It does not run inference.

Preview the complete plan without model work:

```bash
bash run_all.sh --dry-run
```

## 5. Smoke

```bash
bash run_all.sh --smoke
```

This uses one calibration image and one image per benchmark. Smoke signatures
and results live only under `OUTPUT_ROOT/smoke/` and never overwrite formal
outputs. Smoke validates shapes, mappings, finite scores, AWM/FASC plumbing,
background IDs, signatures, and official ECD invocation; it is not a science
result.

## 6. Formal run under tmux

```bash
tmux new -s activesam_v2
bash run_all.sh 2>&1 | tee logs/run_all.log
```

Detach with `Ctrl+B`, then `D`; reconnect with:

```bash
tmux attach -t activesam_v2
```

Fallback:

```bash
nohup bash run_all.sh > logs/run_all.log 2>&1 &
```

Execution order is validation, official-signature verification, deterministic
2k manifest materialization, joint B/C/D calibration, generated-signature
validation, smoke, one full8 traversal per dataset, table aggregation, report,
and provenance.

`run_calibration.sh` is one command for all B/C/D signatures. Each dataset
vocabulary requires its own official-style pass over the same 2k RGB manifest,
but within that pass B/C/D share the image loading, preview, full-resolution
image encoding, Anchor decoding, and active set. The full8 evaluator similarly
produces all four rows during one traversal of each evaluation dataset.

## 7. Resume

Simply rerun the same command:

```bash
bash run_all.sh
```

Calibration resumes from `SIGNATURE_ROOT/checkpoints/` and skips
processed image IDs. Evaluation resumes from each
`OUTPUT_ROOT/eval/<dataset>/partial.pt`. State is saved every 50 calibration
images and every 10 evaluation images. Existing formal outputs are never
silently overwritten.

To intentionally start a new run in an already initialized, runner-owned
`OUTPUT_ROOT`, use `--fresh`. It refuses unmarked, root-like, repository, or
parent paths and never touches historical Stage directories:

```bash
bash run_all.sh --fresh
```

## 8. Results

The final main table is:

```text
OUTPUT_ROOT/tables/main_abcd.csv
OUTPUT_ROOT/tables/main_abcd.md
```

Other key files are `v2_reproduction.csv`, `runtime.csv`,
`reports/ABCD_SERVER_RESULTS.md`, and
`provenance/run_provenance.json`.

If D is ever shown as `BLOCKED`, A/B/C remain valid and runnable; `BLOCKED`
means the frozen FASC score adapter failed its required legacy pixel-exact
compatibility check. D must never be replaced by C or by a new heuristic.

## Scientific safeguards

- Calibration opens only COCO train2017 RGB files; annotation/mask/GT path
  access raises `RuntimeError`.
- AWM weights and fallbacks are fixed and have no CLI override.
- Official ECD code, constants, and class ordering are not tuned.
- C/D retain the Anchor/CPE presence prior; auxiliary presence never becomes
  the ECD prior.
- One full-resolution image encoder call is planned per processed image.
- FASC uses the already-computed `vision_features` and adds no SAM3 forward.
