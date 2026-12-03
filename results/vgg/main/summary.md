# VGG full TEST evaluation

The frozen VGG11-BN evaluation ran on November 16, 2026 on a Tesla T4. It measured 40 configurations (five pools, two precisions and four noise levels) on all 10,000 TEST images, plus reconstruction on the first 512 TEST images using 8-epoch decoders fitted on TRAIN.

- Clean full-model accuracy: **92.39% (9,239/10,000)**.
- All 40 settings stay within the two-percentage-point accuracy budget for the saved seed 404. The lowest accuracy is **91.03%**, at Pool 1 and alpha 0.50.
- Clean FP16 reconstruction SSIM ranges from **0.918** at Pool 1 to **0.146** at Pool 5 under the original attacker budget.
- The corrected global TRAIN-mean control scores **0.134119 SSIM** and **12.651621 dB PSNR**. Only its five control rows were recomputed; the classifier and decoder measurements were preserved.
- Pool 5 FP16 transmits **1,024 tensor bytes**, or **1,079 clean HTTP request-body bytes**, compared with **3,126 body bytes** for raw RGB. Headers and lower-layer framing are excluded.

## Evidence

- [Accuracy: all 40 settings](accuracy_sweep.csv)
- [Reconstruction metrics](reconstruction_metrics.csv)
- [Run settings and environment](run.json)
- [Mean-control correction and original rows](control_correction.json)
- [Joined utility, reconstruction and clean timing references](combined_results.csv)
- [Source checksums and measurement scope](evidence_audit.json)
- [Separate clean CPU HTTP benchmark](../../networking/http_baseline/README.md)

The 28.2-second evaluation runtime is not request latency. The HTTP timings use a separate CPU setup and clean activations; positive-noise HTTP latency was not measured. Pilot example grids use a disjoint TRAIN holdout rather than the final TEST subset.

## Follow-up studies

The [robustness experiments](../../../misc/methodology/robustness.md) extend attacker duration to 120 epochs, repeat FP16 accuracy with noise seeds 404–406, and compare predicted-class mean controls and image re-identification. Their evidence is in `results/vgg/attacker_duration/`, `results/vgg/controls/`, `results/vgg/noise_sweep/` and `results/comparison/reidentification/`. The [report](../../../report/report.pdf) integrates those findings; the original 8-epoch measurements alone do not describe the strongest evaluated attacker.
