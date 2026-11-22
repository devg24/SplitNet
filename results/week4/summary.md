# Week 4 Final TEST Results Summary

The final frozen evaluation was executed on November 16, 2026 on an NVIDIA Tesla T4 GPU in 28.2 seconds. It evaluated all **40 accuracy configurations** across the full 10,000 CIFAR-10 TEST dataset, and measured **reconstruction leakage** on 512 held-out TEST images across all five VGG11-BN max-pooling splits using the frozen Week 3 decoders.

---

## 1. Clean Classification Baseline

* **Full local reference accuracy:** **92.39% (9,239 / 10,000)** on CIFAR-10 TEST.
* **Split equivalence:** At $\alpha = 0$, FP32 split inference at all five pooling layers reproduced the unsplit model predictions with zero logit discrepancy ($< 10^{-6}$) and **92.39% accuracy**, exactly matching the Week 1 baseline.

---

## 2. Accuracy Under Noise (40 Configurations on TEST)

All 40 evaluated configurations met the project's **two-percentage-point (2.0 pp) accuracy drop budget**.

* **Deep splits are exceptionally resilient to noise:** At Pool 5, relative noise $\alpha = 0.50$ caused an accuracy drop of only **0.01 percentage points** (92.38% vs 92.39%).
* **Shallow splits show mild degradation under high noise:** The worst observed degradation across the entire grid occurred at Pool 1 with $\alpha = 0.50$, yielding **91.03% accuracy** (a drop of **1.36 pp**, well within the 2.0 pp budget).
* **FP16 transmission penalty:** Casting activations to FP16 before transmission caused virtually zero accuracy loss ($\le 0.01\text{ pp}$) across all pools and noise levels.

| Split | Shape | Precision | $\alpha = 0.0$ Acc (drop) | $\alpha = 0.05$ Acc (drop) | $\alpha = 0.20$ Acc (drop) | $\alpha = 0.50$ Acc (drop) | Meets 2pp Budget? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pool 1** | $64 \times 16 \times 16$ | FP32 | 92.39% (0.00 pp) | 92.36% (0.03 pp) | 92.07% (0.32 pp) | 91.03% (1.36 pp) | ✅ Yes |
| | | FP16 | 92.39% (0.00 pp) | 92.36% (0.03 pp) | 92.06% (0.33 pp) | 91.03% (1.36 pp) | ✅ Yes |
| **Pool 2** | $128 \times 8 \times 8$ | FP32 | 92.39% (0.00 pp) | 92.40% (-0.01 pp) | 92.38% (0.01 pp) | 91.95% (0.44 pp) | ✅ Yes |
| | | FP16 | 92.40% (-0.01 pp) | 92.40% (-0.01 pp) | 92.38% (0.01 pp) | 91.95% (0.44 pp) | ✅ Yes |
| **Pool 3** | $256 \times 4 \times 4$ | FP32 | 92.39% (0.00 pp) | 92.38% (0.01 pp) | 92.26% (0.13 pp) | 91.81% (0.58 pp) | ✅ Yes |
| | | FP16 | 92.39% (0.00 pp) | 92.38% (0.01 pp) | 92.26% (0.13 pp) | 91.81% (0.58 pp) | ✅ Yes |
| **Pool 4** | $512 \times 2 \times 2$ | FP32 | 92.39% (0.00 pp) | 92.38% (0.01 pp) | 92.32% (0.07 pp) | 92.21% (0.18 pp) | ✅ Yes |
| | | FP16 | 92.39% (0.00 pp) | 92.38% (0.01 pp) | 92.32% (0.07 pp) | 92.21% (0.18 pp) | ✅ Yes |
| **Pool 5** | $512 \times 1 \times 1$ | FP32 | 92.39% (0.00 pp) | 92.40% (-0.01 pp) | 92.37% (0.02 pp) | 92.38% (0.01 pp) | ✅ Yes |
| | | FP16 | 92.39% (0.00 pp) | 92.40% (-0.01 pp) | 92.37% (0.02 pp) | 92.38% (0.01 pp) | ✅ Yes |

*(Negative drop indicates a 1-image improvement due to regularizing perturbation).*

---

## 3. Held-Out Reconstruction Quality (TEST Subset)

Reconstruction metrics were evaluated on **512 unseen CIFAR-10 TEST images** using the frozen decoders trained during Week 3 on disjoint TRAIN partitions.

* **TEST Mean-Image Control Baseline:** SSIM = **0.137**, PSNR = **12.66 dB**.
* **Split depth is the primary privacy barrier:** Moving from Pool 1 to Pool 5 drops SSIM from **0.918** down to **0.145** (within 0.008 of the uninformative mean-image control).
* **Additive noise provides privacy at shallow layers:** At Pool 1, noise aware decoders show SSIM falling from 0.918 ($\alpha = 0$) to 0.845 ($\alpha = 0.50$). However, shallow activations still leak significant perceptual structure even with noise.
* **Deepest representation (Pool 5) resists reconstruction entirely:** Even a noise-aware attacker trained with full knowledge of the model and noise level achieves only **0.145 SSIM** and **13.06 dB PSNR** on Pool 5, essentially destroying visual reconstruction capability.

| Split | Clean FP16 SSIM | Clean FP16 PSNR (dB) | Noise-Aware ($\alpha = 0.05$) SSIM | Noise-Aware ($\alpha = 0.20$) SSIM | Noise-Aware ($\alpha = 0.50$) SSIM | Noise-Aware ($\alpha = 0.50$) PSNR (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pool 1** | 0.918 | 26.98 dB | 0.885 | 0.879 | 0.845 | 24.23 dB |
| **Pool 2** | 0.693 | 20.21 dB | 0.672 | 0.669 | 0.647 | 19.35 dB |
| **Pool 3** | 0.387 | 16.97 dB | 0.369 | 0.367 | 0.356 | 16.43 dB |
| **Pool 4** | 0.194 | 14.04 dB | 0.186 | 0.184 | 0.175 | 13.61 dB |
| **Pool 5** | 0.146 | 13.07 dB | 0.145 | 0.145 | 0.145 | 13.06 dB |
| *Mean Control* | *0.137* | *12.66 dB* | — | — | — | — |

---

## 4. Communication & Payload Costs

Payload sizes are strictly determined by activation shapes and precision (invariant to noise level):

| Mode | Shape | Precision | Tensor Payload Bytes | Reduction vs. Raw RGB (3,072 B) |
| :--- | :---: | :---: | :---: | :---: |
| **Raw RGB** | $3 \times 32 \times 32$ | uint8 | 3,072 B | Baseline (0%) |
| **Pool 1** | $64 \times 16 \times 16$ | FP32 / FP16 | 65,536 B / 32,768 B | +2,033% / +967% (Expansion) |
| **Pool 2** | $128 \times 8 \times 8$ | FP32 / FP16 | 32,768 B / 16,384 B | +967% / +433% (Expansion) |
| **Pool 3** | $256 \times 4 \times 4$ | FP32 / FP16 | 16,384 B / 8,192 B | +433% / +167% (Expansion) |
| **Pool 4** | $512 \times 2 \times 2$ | FP32 / FP16 | 8,192 B / 4,096 B | +167% / +33% (Expansion) |
| **Pool 5** | $512 \times 1 \times 1$ | FP32 / FP16 | 2,048 B / **1,024 B** | -33.3% / **-66.7%** (Reduction) |

---

## 5. Key Trade-off Conclusions

1. **The "Optimal" Pareto Point is Pool 5 in FP16:**
   * **Utility:** 92.38% test accuracy (only 0.01 pp drop).
   * **Privacy:** Reconstructed SSIM of 0.145 (indistinguishable from the dataset mean baseline).
   * **Communication:** 1,024 bytes per image (66.7% payload reduction vs raw RGB).
2. **Intermediate Splitting Pitfall:**
   * Splitting at Pools 1–4 incurs significant payload expansion (up to $21\times$ raw RGB) while leaking substantial perceptual information (SSIM up to 0.918).
   * Additive Gaussian noise is insufficient on its own to secure shallow representations without severe utility degradation. Depth is required.

---

## Data and Figures Artifacts

* Raw Accuracy CSV: [`results/week4/accuracy_sweep.csv`](accuracy_sweep.csv)
* Raw Reconstruction CSV: [`results/week4/reconstruction_metrics.csv`](reconstruction_metrics.csv)
* Run Metadata & Timings: [`results/week4/run.json`](run.json)
* Accuracy vs Noise Figure: [`results/week4/figures/accuracy_vs_noise.png`](figures/accuracy_vs_noise.png)
* Reconstruction vs Noise Figure: [`results/week4/figures/reconstruction_vs_noise.png`](figures/reconstruction_vs_noise.png)
* Payload by Split Figure: [`results/week4/figures/payload_vs_split.png`](figures/payload_vs_split.png)
* Privacy-Utility Tradeoff Scatter: [`results/week4/figures/tradeoff_scatter.png`](figures/tradeoff_scatter.png)
