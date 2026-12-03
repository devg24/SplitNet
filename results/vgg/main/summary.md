# Week 4 Final TEST Results Summary

The final frozen evaluation was executed on November 16, 2026 on an NVIDIA Tesla T4 GPU in 28.2 seconds. It evaluated all **40 accuracy configurations** across the full 10,000 CIFAR-10 TEST dataset, and measured **reconstruction leakage** on 512 held-out TEST images across all five VGG11-BN max-pooling splits using the frozen Week 3 decoders.

---

## 1. Clean Classification Baseline

* **Full local reference accuracy:** **92.39% (9,239 / 10,000)** on CIFAR-10 TEST.
* **Clean FP32 accuracy:** All five pools achieved **92.39%**, matching the reference correct count. Week 1 separately checked logit equivalence; the Week 4 sweep does not save logits or per-image prediction disagreements.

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

*(A negative drop records one additional correct image; the cause has not been established.)*

---

## 3. Held-Out Reconstruction Quality (TEST Subset)

Reconstruction metrics were evaluated on **512 unseen CIFAR-10 TEST images** using the frozen decoders trained during Week 3 on disjoint TRAIN partitions.

* **Corrected TRAIN-derived control:** SSIM = **0.134119**, PSNR = **12.651621 dB**, MSE = **0.062735669**. The mean uses 4,096 saved Week 3 `decoder_train` TRAIN images and is scored on the first 512 TEST images.
* **Correction provenance:** The old TEST-derived mean scored 0.137245 SSIM and 12.663041 dB. Only the five control rows changed; accuracy and decoder rows are preserved. See [correction manifest](control_correction.json) for the old rows, indices, hashes, and correction environment. The original run's runtime and seed are unchanged and describe the original evaluation.
* **Split-depth observation:** Clean FP16 decoder SSIM decreases from 0.918 at Pool 1 to 0.146 at Pool 5 under this decoder family and training budget.
* **Noise comparison:** Pool 1 clean SSIM is 0.918; the separately trained noise-aware decoder at alpha 0.50 scores 0.845. Clean-to-noisy comparisons change decoder weights as well as the intervention. Positive noise levels share noise-aware weights within each pool.
* **Pool 5, FP16, alpha 0.50:** SSIM **0.145287**, PSNR **13.063171 dB**: approximately **0.01117 SSIM and 0.41155 dB above the corrected control**. This does not prove absent leakage, statistical equivalence, or robustness to other attacks.

| Split | Clean FP16 SSIM | Clean FP16 PSNR (dB) | Noise-Aware ($\alpha = 0.05$) SSIM | Noise-Aware ($\alpha = 0.20$) SSIM | Noise-Aware ($\alpha = 0.50$) SSIM | Noise-Aware ($\alpha = 0.50$) PSNR (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pool 1** | 0.918 | 26.98 dB | 0.885 | 0.879 | 0.845 | 24.23 dB |
| **Pool 2** | 0.693 | 20.21 dB | 0.672 | 0.669 | 0.647 | 19.35 dB |
| **Pool 3** | 0.387 | 16.97 dB | 0.369 | 0.367 | 0.356 | 16.43 dB |
| **Pool 4** | 0.194 | 14.04 dB | 0.186 | 0.184 | 0.175 | 13.61 dB |
| **Pool 5** | 0.146 | 13.07 dB | 0.145 | 0.145 | 0.145 | 13.06 dB |
| *TRAIN Mean Control* | *0.134* | *12.65 dB* | — | — | — | — |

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

## 5. Trade-offs and evidence limits

Pool 5 FP16 at alpha 0.50 measured 92.38% accuracy, 0.145287 SSIM, and 1,024 tensor bytes per image. At alpha 0.20 accuracy is 92.37%; at alpha 0.05 it is 92.40%. We do not assert one configuration dominates every alternative. Pool 5 runs nearly all feature extraction on the edge, and the trade-off depends on the deployment and measured attacker.

The recorded Week 2 clean HTTP request bodies are 1,079 bytes for Pool 5 FP16 versus 3,126 bytes for raw RGB (**65.5% body-byte reduction**). Body counts exclude headers and lower-layer framing. In the emulated 5 Mbps / +20 ms RTT profile, the clean CPU HTTP p50 values are 38.29 ms and 42.16 ms, respectively. Noise-aware HTTP latency is **not measured**; do not present the Week 4 evaluation-job runtime as request latency.

The repository documents **one final seed (404)**, one decoder training budget, and one model/dataset. No independent repeated-seed confirmation or team review evidence was found. A failed Slurm traceback and an empty error file do not establish successful independent repeats. TEST reconstruction grids remain pending because frozen decoder/classifier weights are not present in this checkout. Existing Week 3 grids use a TRAIN holdout, not TEST.

New [combined results](combined_results.csv) join the 40 conditions with explicit source references and clean latency reference columns; [latency summary](latency_summary.csv) contains 45 case/profile rows representing 4,500 observations. [Evidence audit](evidence_audit.json) records source hashes and unresolved checks. Latency is laptop CPU loopback with application-level link delay emulation; final utility/reconstruction is a separate GPU experiment. Empirical SSIM/PSNR do not constitute formal privacy guarantees.

---

## Data and Figures Artifacts

* Raw Accuracy CSV: [`results/vgg/main/accuracy_sweep.csv`](accuracy_sweep.csv)
* Raw Reconstruction CSV: [`results/vgg/main/reconstruction_metrics.csv`](reconstruction_metrics.csv)
* Run Metadata & Timings: [`results/vgg/main/run.json`](run.json)
* Accuracy vs Noise Figure: [`results/vgg/main/figures/accuracy_vs_noise.png`](figures/accuracy_vs_noise.png)
* Reconstruction vs Noise Figure: [`results/vgg/main/figures/reconstruction_vs_noise.png`](figures/reconstruction_vs_noise.png)
* Payload by Split Figure: [`results/vgg/main/figures/payload_vs_split.png`](figures/payload_vs_split.png)
* Privacy-Utility Tradeoff Scatter: [`results/vgg/main/figures/tradeoff_scatter.png`](figures/tradeoff_scatter.png)

* Clean HTTP latency by profile: [`figures/latency_by_profile.png`](figures/latency_by_profile.png). Bars show p50; markers show p95, 100 observations per case. No noisy HTTP timing is claimed.
* Reconstruction plot: alpha zero uses a separately trained clean decoder; positive levels use the shared noise-aware decoder. The reference is the corrected TRAIN mean.
