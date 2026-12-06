# Experimental evidence

Start with summary tables, then follow an individual run when you need settings or per-request measurements. Measurements are preserved; metadata uses current descriptive paths. [manifest.json](manifest.json) records SHA-256 checksums for the retained numerical evidence and input artifacts.

| Study | Primary entry points |
| --- | --- |
| VGG baseline | `vgg/baseline/README.md`, `baseline.json` |
| Clean HTTP reference | `networking/http_baseline/README.md`, `baseline.json`, `requests.csv` |
| VGG pilot and full evaluation | `vgg/pilot/summary.md`, `vgg/main/summary.md`, `vgg/main/accuracy_sweep.csv` |
| VGG attacker duration | `vgg/attacker_duration/metrics.csv`, `run.json` |
| VGG controls and noise | `vgg/controls/controls.csv`, `vgg/noise_sweep/` |
| ViT classification | [ViT guide](vit/README.md), `vit/accuracy_full/accuracy.csv` |
| ViT reconstruction | `vit/reconstruction/epochs_20/`, `epochs_60/`, `epochs_120/`, `tokens_49/` |
| Image matching | `comparison/reidentification/reid.csv` |
| Compute profiles | `compute/split_costs.csv`, `compute/t4_cloud_compute.csv` |
| Static network comparisons | `networking/static/cpu/`, `networking/static/t4_estimate/summary.csv` |
| Adaptive policies | `networking/adaptive/cpu/`, `networking/adaptive/t4_replay/summary.csv` |
| Modeled edge slowdown | `networking/edge_crossover/crossover.csv` |

## Reading a run

`run.json` records settings and provenance; `metrics.csv`, `accuracy.csv`, or `summary.csv` contains aggregate measurements; per-image/request files retain the detailed observations. Calibration and test traces are distinct. CPU service, T4 estimates, and T4 replay have separate folders.

New runs should use a separate output directory; ignored `results/tmp/` is available for smoke checks.
