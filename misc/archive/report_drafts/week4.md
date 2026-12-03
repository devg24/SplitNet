# SplitNet: Section 5 — Results Draft

*Revised November 23, 2026 after the Week 5 evidence audit and mean-control correction.*

## 5. Experimental Results

We report classification utility, visual reconstruction under the evaluated cloud attacker, and communication costs for CIFAR-10 VGG11-BN. The final evaluation used seed 404, a Tesla T4 GPU, all 10,000 TEST images for accuracy, and the first 512 TEST images for reconstruction. The recorded 28.2 seconds is evaluation-job runtime, not per-request latency. Only one final evaluation seed is documented; these results do not establish variation across independently trained attackers or repeated noise seeds.

### 5.1 Classification Utility Under Activation Noise

The full-local reference achieved 92.39% accuracy (9,239/10,000). All 40 conditions (five pools, two precisions, four noise levels) met the two-percentage-point budget, whose threshold is 90.39%. Clean FP32 split accuracy equals the reference at every pool. Week 1 separately verified numerical logit equivalence; Week 4 saves correct counts, not per-image logit differences or prediction IDs.

The worst recorded condition was Pool 1 at alpha 0.50: 91.03%, a 1.36-point drop. At Pool 5, FP16 accuracies at alpha 0.05, 0.20, and 0.50 were 92.40%, 92.37%, and 92.38%, respectively. A one-image increase is an observed count; its cause is not established. FP16-versus-FP32 accuracy differences were at most 0.01 percentage points in this run.

### 5.2 Input Reconstruction Under the Evaluated Attacker

Decoders were trained on 4,096 auxiliary TRAIN images, with a disjoint 256-image tuning subset, width 24, eight epochs, Adam at 0.001, and an RGB MSE objective. There is one separately trained clean decoder and one noise-aware decoder per pool. The noise-aware weights are shared across positive noise levels and precisions and receive the known alpha as input. Comparing alpha zero with positive alpha changes both the intervention and the trained decoder; comparisons among positive levels use the same noise-aware weights.

The input-independent control now uses the exact Week 3 `decoder_train` TRAIN indices. Evaluated on the same 512 TEST images, it scores **0.134119 SSIM, 12.651621 dB PSNR, and 0.062735669 MSE**. The original control incorrectly used the evaluated TEST images and scored 0.137245 SSIM and 12.663041 dB. Only the five control rows were corrected; frozen decoder rows and the accuracy sweep were preserved. `results/vgg/main/control_correction.json` records the original rows, source hashes, indices, and correction environment.

With clean FP16 transmission, reconstruction SSIM declines with split depth: 0.918, 0.693, 0.387, 0.194, and 0.146 at Pools 1–5. At Pool 1, the separately trained noise-aware decoder at alpha 0.50 scores 0.845 SSIM and 24.23 dB, so substantial reconstruction quality remains under the tested noise.

At Pool 5 with FP16 and alpha 0.50, the evaluated noise-aware decoder achieved **0.145287 SSIM and 13.063171 dB PSNR**. These values are approximately **0.01117 SSIM and 0.41155 dB above the corrected mean-image control**. This is low reconstruction quality under this decoder family, data, seed, and training budget. It does not establish statistical equivalence to the control, absence of visual leakage, or resistance to other attackers. TEST decoder grids have not yet been generated because the frozen checkpoint files are not in this checkout; Week 3 grids depict a TRAIN holdout and must retain that label.

### 5.3 Communication and Network Costs

Pool 5 FP16 requires 1,024 tensor bytes per image versus 3,072 raw uint8 RGB bytes, a **66.7% tensor-byte reduction**. The measured single-image HTTP request bodies are 1,079 versus 3,126 bytes, a **65.5% body-byte reduction**. These definitions exclude HTTP headers and lower-layer framing. Pools 1–4 expand tensor bytes relative to raw RGB, including Pool 4 FP16 at 4,096 bytes.

Latency comes from the separate Week 2 laptop-CPU experiment: 100 sequential requests per case after five warm-ups, with batch size one. HTTP is loopback; shaped profiles add application delays for configured rates and RTT. They do not simulate packet loss, congestion, or retransmissions. In the 5 Mbps / +20 ms RTT profile, clean Pool 5 FP16 measured **38.29 ms p50**, compared with **42.16 ms** for raw upload. The new latency-by-profile figure reports p50 and p95 from the saved Week 2 data. These are clean HTTP measurements; noisy HTTP latency has not been measured.

### 5.4 Joint Reconstruction–Utility–Network Trade-off

Pool 5 FP16 combines the smallest tested tensor payload with low reconstruction scores and accuracy within budget. At alpha 0.50 it scores 92.38% accuracy, 0.145287 SSIM, and 1,024 tensor bytes. At alpha 0.20 its accuracy is 92.37%, not 92.38%. No single optimum or dominance over every configuration is asserted: choices depend on the metrics, attacker, accuracy differences, and edge-compute requirements. Pool 5 runs nearly all feature extraction on the edge.

`results/vgg/main/combined_results.csv` joins all 40 accuracy/reconstruction conditions with byte counts and explicitly labeled clean latency references. Its source manifest is `evidence_audit.json`. Clean timings repeated alongside positive-noise rows are reference values, not measurements of those noisy conditions.

### 5.5 Limitations and Outstanding Verification

The scope is one architecture, one low-resolution dataset, one final evaluation seed, and one decoder training budget. SSIM/PSNR are empirical reconstruction metrics, not formal privacy guarantees, and cannot exclude stronger inversion attacks or other leakage. Different split depths also change decoder capacity. The TRAIN-derived utility pilot is distinct from final TEST reporting. Networking uses laptop CPU and application-level emulation, while final accuracy/reconstruction uses the course GPU. Repeated-seed confirmation, frozen-weight TEST example grids, and independent teammate reproduction/review remain pending. No additional model or dataset claims follow from these experiments.
