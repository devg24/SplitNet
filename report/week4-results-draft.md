# SplitNet: Section 5 — Results Draft

*Working paper draft for Section 5 (Results), incorporating frozen empirical findings from Weeks 1–4 on CIFAR-10 TEST.*

---

## 5. Experimental Results

We evaluate SplitNet across three interconnected axes: classification accuracy (utility), visual reconstruction quality under a noise-aware attacker (privacy), and payload size/transmission latency (communication cost). All classification results are evaluated on the full 10,000-image CIFAR-10 test partition against our verified 92.39% full-local baseline. Reconstruction attacks are evaluated on a held-out 512-image subset of the test partition using decoders trained strictly on disjoint training data.

### 5.1 Classification Utility Under Activation Noise

Figure 1 illustrates top-1 classification accuracy across all 40 evaluated configurations (5 pooling splits $\times$ 2 transmission precisions $\times$ 4 relative noise levels $\alpha \in \{0.0, 0.05, 0.20, 0.50\}$).

The clean full-model reference achieved 92.39% accuracy (9,239 / 10,000 images). Unmodified split inference at all five pooling boundaries reproduced this clean baseline identically with zero logit disagreement within $10^{-6}$ numerical tolerance.

Across the entire 40-configuration grid, every single condition remained well within our pre-specified 2.0 percentage-point (pp) accuracy degradation budget:
1. **Depth confers noise robustness:** Deeper feature representations exhibit remarkable resilience to isotropic additive Gaussian perturbations. At Pool 5 ($512 \times 1 \times 1$), even the maximum noise level ($\alpha = 0.50$) incurred an accuracy drop of only 0.01 pp (92.38% vs. 92.39%). Similarly, Pool 4 dropped only 0.18 pp (92.21%).
2. **Shallow split vulnerability:** In contrast, early layers are substantially more sensitive to activation noise. At Pool 1 ($64 \times 16 \times 16$), accuracy fell monotonically with noise: 92.36% at $\alpha = 0.05$ (0.03 pp drop), 92.07% at $\alpha = 0.20$ (0.32 pp drop), and 91.03% at $\alpha = 0.50$ (1.36 pp drop).
3. **Transmission precision impact:** FP16 quantization introduces virtually negligible classification penalty ($\le 0.01\text{ pp}$) across all splits and noise levels compared to FP32 transmission.

### 5.2 Input Reconstruction Leakage

We evaluated an honest-but-curious cloud adversary equipped with convolutional reconstruction decoders trained on auxiliary CIFAR-10 training images. Table 2 and Figure 2 present structural similarity (SSIM) and peak signal-to-noise ratio (PSNR) on 512 held-out test images. An uninformative mean-image control computed from training data yields an SSIM of 0.137 and PSNR of 12.66 dB.

Our empirical findings reveal:
1. **Split depth is the decisive privacy mechanism:** For clean unperturbed activations ($\alpha = 0.0$), reconstruction quality collapses as the split point moves deeper into the network. Pool 1 activations allow near-perfect image recovery with an SSIM of 0.918 and PSNR of 26.98 dB. Moving to Pool 2 drops SSIM to 0.693; Pool 3 drops to 0.387; Pool 4 drops to 0.194; and Pool 5 drops to 0.146.
2. **Noise mitigates leakage at shallow layers but cannot overcome spatial preservation:** At Pool 1, applying noise-aware training reduces reconstruction SSIM from 0.918 down to 0.845 at $\alpha = 0.50$. While noticeable, significant perceptual and semantic contours remain recoverable.
3. **Pool 5 resists reconstruction entirely:** At Pool 5, the representation is spatially collapsed ($1 \times 1$). Even a specialized noise-aware decoder trained to invert these features achieves an SSIM of only 0.145 (within 0.008 of the input-independent mean-image control). Under this split, the adversary cannot extract intelligible visual representations of the original input.

### 5.3 Communication and Network Costs

Table 1 details per-image tensor payload sizes across split points:
* **Activation expansion in early layers:** Intermediate activations at Pools 1 through 4 produce larger data payloads than simply transmitting the raw 8-bit RGB image (3,072 bytes). Pool 1 in FP32 transmits 65,536 bytes per image ($21.3\times$ raw RGB); in FP16 it transmits 32,768 bytes ($10.7\times$). Pool 4 in FP16 transmits 4,096 bytes ($1.33\times$ raw RGB).
* **Communication reduction at the bottleneck:** Only Pool 5 achieves communication compression relative to raw image upload. In FP32, Pool 5 transmits 2,048 bytes (33.3% reduction); in FP16, it transmits **1,024 bytes per image**, representing a **66.7% payload reduction** compared to raw RGB.
* **Latency under constrained networks:** In our Week 2 benchmark under an emulated 5 Mbps bandwidth-limited link, single-image inference median latency dropped from 103.7 ms at Pool 1 (FP16) down to 38.3 ms at Pool 5 (FP16), outperforming raw image upload (42.2 ms).

### 5.4 Joint Privacy–Utility–Network Trade-off

Figure 3 synthesizes these three dimensions into a unified trade-off analysis. The empirical evidence demonstrates a clear optimal operating point:

**Pool 5 with FP16 transmission and moderate noise ($\alpha = 0.20$ to $0.50$) dominates all alternative configurations:**
* **Utility:** Retains 92.38% top-1 accuracy (a negligible 0.01 pp drop against full-local inference).
* **Privacy:** Reconstructed SSIM of 0.145 is essentially at the floor of the dataset mean control (0.137), eliminating visual reconstruction leakage.
* **Network efficiency:** Yields the lowest payload of any configuration (1,024 bytes/image, 66.7% smaller than raw RGB), directly reducing transmission latency on bandwidth-constrained links.

Conversely, intermediate splits (Pools 1–3) represent an unfavorable trade-off: they expand network payload, increase edge-to-cloud communication latency, and leak substantial visual information to the cloud provider.

### 5.5 Limitations and Caveats

These findings must be contextualized by the scope of this study:
1. **Single architecture and dataset:** Results are demonstrated on VGG11-BN and CIFAR-10 ($32 \times 32$). While architectural scaling trends are expected to hold, feature expansion bottlenecks in modern Vision Transformers or high-resolution datasets may alter specific layer trade-offs.
2. **Empirical vs. formal privacy:** SSIM and PSNR measure reconstruction quality against a specific convolutional decoder architecture and training budget. They do not constitute formal differential privacy guarantees, nor do they rule out alternative inversion techniques (e.g., generative diffusion priors).
3. **Emulated networking:** Latency measurements were collected over loopback with application-level delay shaping; production wide-area wireless networks with packet loss and retransmissions may show additional variance.
