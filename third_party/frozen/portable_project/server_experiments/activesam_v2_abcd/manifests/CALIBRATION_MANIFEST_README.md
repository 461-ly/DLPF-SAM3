# Calibration manifest materialization

`calibration_coco2k.txt` is deliberately materialized from the server's actual
COCO train2017 directory rather than fabricated on the Windows preparation
machine, which has no train2017 RGB pool.

The deterministic procedure is:

1. verify exactly 118,287 `.jpg` files;
2. sort relative paths lexicographically, matching the official dataset scan;
3. take every 12th image (the official ~9858 candidate pool);
4. choose exactly 2,000 evenly-spaced positions including both endpoints;
5. write relative paths with LF newlines;
6. refuse to replace a different existing manifest.

`run_all.sh` performs this once before calibration. B/C/D always load that same
file, and checkpoint resume refuses a changed SHA256.
