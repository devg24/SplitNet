# Experimental evidence

Start with summary tables, then follow an individual run when you need settings or per-request measurements. Numerical evidence was relocated without rewriting the saved CSVs, arrays, logs, or JSON run records. Previous locations are recorded in [the move map](../misc/organization/path_map.csv).

| Study | Primary entry points |
| --- | --- |
| VGG baseline | `vgg/baseline/README.md`, `baseline.json` |
| Legacy HTTP | `networking/legacy_http/README.md`, `baseline.json`, `requests.csv` |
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
| Historical reproduction checks | `reproduction/reproduction.md`, environment and test records |

## Reading a run

`run.json` records settings and provenance; `metrics.csv`, `accuracy.csv`, or `summary.csv` contains aggregate measurements; per-image/request files retain the detailed observations. Calibration and test traces are distinct. CPU service, T4 estimates, and T4 replay have separate folders.

A frozen metadata field can still name its original path. It is historical provenance, not a current launch command. Use `misc/organization/path_map.csv` to resolve it. New runs should use a separate output directory; ignored `results/tmp/` is available for smoke checks.
