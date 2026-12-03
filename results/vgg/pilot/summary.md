# VGG noise and reconstruction pilot

The CPU run completed on November 13, 2026 in 8.9 minutes. It measured 60 utility conditions on 2,048 validation images and 40 reconstruction conditions on 512 held-out images. The holdout comes from CIFAR-10 TRAIN and is disjoint from decoder training, tuning, calibration, and utility validation.

## Utility pilot

The clean classifier got **2,048/2,048 correct** on the TRAIN-derived utility validation subset. These images may have been used to train the original classifier. The drop estimates are paired comparisons on this subset. The [full TEST evaluation](../main/summary.md) reports accuracy using the frozen settings.

| Relative noise (alpha) | Worst accuracy across all 10 pool/precision cases | Worst drop (percentage points) | Selected |
| ---: | ---: | ---: | :---: |
| 0.00 | 100.00% | 0.000 | Yes |
| 0.05 | 100.00% | 0.000 | Yes |
| 0.10 | 99.95% | 0.049 |  |
| 0.20 | 99.90% | 0.098 | Yes |
| 0.30 | 99.90% | 0.098 |  |
| 0.50 | 99.56% | 0.439 | Yes |

Selected relative levels are **0, 0.05, 0.2, 0.5**. The maximum candidate level was within the two-point budget in every measured case. The larger pilot grid stops at 0.50. [Full utility results](utility_pilot.csv)

## Held-out reconstruction

The table compares the clean decoder with a noise-aware decoder at the highest selected relative level. Both rows for a given pool use FP16 transmission and the same 512 holdout images. The TRAIN mean-image control scored **0.131 SSIM** and **12.85 dB**. The CSV includes both precisions at all four selected levels.

| Pool | Clean SSIM | Noise-aware SSIM at alpha 0.50 | Clean PSNR (dB) | Noise-aware PSNR at alpha 0.50 (dB) | Examples |
| --- | ---: | ---: | ---: | ---: | --- |
| Pool1 | 0.918 | 0.844 | 26.97 | 24.21 | [Preview](pool1_examples.png) |
| Pool2 | 0.680 | 0.637 | 19.97 | 19.15 | [Preview](pool2_examples.png) |
| Pool3 | 0.373 | 0.349 | 16.86 | 16.44 | [Preview](pool3_examples.png) |
| Pool4 | 0.189 | 0.172 | 14.07 | 13.72 | [Preview](pool4_examples.png) |
| Pool5 | 0.141 | 0.141 | 13.20 | 13.20 | [Preview](pool5_examples.png) |

Every evaluated decoder condition outperformed the mean-image control on both metrics. The comparisons reflect the specified architecture, one training seed per pool, and an eight-epoch training budget. The clean and noise-aware rows use separately trained models. Use the noise-aware rows in the CSV to compare different positive noise levels with the same decoder weights.

[Reconstruction metrics](reconstruction_metrics.csv) · [Run configuration and training histories](run.json) · [Exact partition indices](partitions.json) · [Methodology and reproduction](../../../misc/methodology/vgg_reconstruction.md)
