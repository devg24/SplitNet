# Robustness experiments

Attacker strength, controls, noise frontier, re-identification and latency crossover. All runs used the team MacBook (Apple M2 Pro,
PyTorch 2.15.0; MPS for training, CPU for the control). No latency is measured, so the hardware does not
change any metric beyond float rounding. Reproduction checks: the 8-epoch VGG decoders reproduce the
Week 4 TEST SSIM within 0.003 at every pool, the global-mean control reproduces 0.134118 exactly, the
seed-404 noise sweep reproduces the Week 4 accuracies (one image differs at Pool 3), and the saved T4
ViT decoders score 0.86646 / 0.81646 / 0.77820 SSIM on Mac-computed tokens (reported: 0.8665 / 0.8165 / 0.7782).

| Experiment | Command | Output |
| --- | --- | --- |
| Class-conditional control | `python -m splitnet.robustness control` | `control/controls.csv` |
| VGG attacker duration | `python -m splitnet.robustness attack --device mps` | `attack/metrics.csv` (the command writes `metrics_<pools>.csv`; renamed for the full run) |
| Noise seeds and frontier | `python -m splitnet.robustness noise`; `... noise --alphas 0.6 0.7 0.8 1.5 2.5 --tag _fine`; `... noise-recon --epochs 120 --checkpoints 8 120` | `noise/` |
| 49-token ViT attacker | `python -m splitnet.robustness_vit --epochs 120` (extract `misc/splitnet_vit_privacy_results_epochs_120.zip` to `vit49/src/` first) | `vit49/results.csv` |
| Re-identification | `python -m splitnet.robustness reid` | `reid/reid.csv` |
| Edge crossover | `python -m splitnet.robustness crossover` | `crossover/crossover.csv` |

Scope notes: one training seed per decoder; re-identification uses a 512-image gallery (pixel-space
nearest neighbour), so rank-1 rates would fall with a larger gallery. Noise-frontier alphas were read
off the TEST accuracy sweep (largest level within the 2-point budget on all three seeds), so they trace a
descriptive frontier, not a validated setting. Weights and reconstruction tensors are git-ignored.
