# Server checklist

- [ ] Archive SHA256 matches the preparation report.
- [ ] `configs/server_paths.yaml` contains Linux paths only.
- [ ] Eight dataset roots exist and image counts match the official loaders.
- [ ] COCO train2017 contains exactly 118,287 RGB JPG images.
- [ ] SAM3 checkpoint exists and its SHA256 is recorded.
- [ ] `bash validate_server.sh` returns PASS.
- [ ] `bash run_all.sh --dry-run` lists A/B/C/D and no Windows path.
- [ ] `bash run_all.sh --smoke` completes in isolated `outputs/smoke`.
- [ ] Formal run is started inside tmux/nohup.
- [ ] Calibration manifest has exactly 2,000 unique rows and one SHA256.
- [ ] B/C/D signature metadata has identical manifest SHA256 and class order.
- [ ] Full8 loader counts are recorded before accepting results.
- [ ] `main_abcd.csv`, `v2_reproduction.csv`, `runtime.csv`, report and provenance exist.
- [ ] COCO-Object is additionally reported in the 7-dataset-excluding-COCO mean.
