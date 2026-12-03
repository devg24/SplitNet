# SplitNet — Decision log (Week 1)

## Research question
Does the choice of split depth, transport precision, and moderate activation noise reduce input reconstruction while preserving CIFAR-10 classification accuracy? What are the network and edge-compute costs?

## Architecture and data
- CIFAR-10, 32x32 RGB, normalized using mean `[0.4914, 0.4822, 0.4465]` and std `[0.2471, 0.2435, 0.2616]`.
- CIFAR-10 VGG11-BN checkpoint from [huyvnphan/PyTorch_CIFAR10](https://github.com/huyvnphan/PyTorch_CIFAR10).
- Evaluate splits after all five max-pooling layers (zero-based feature indices 3, 7, 14, 21, 28). The original baseline sampled Pools 1, 3, and 5. We added Pools 2 and 4 to compare every pooling boundary.
- Reference baseline = full model evaluated in FP32; compare unmodified split to the same original model.

## Threat model
- Honest-but-curious **cloud provider** can inspect decrypted activations because it is the intended recipient, and knows model architecture/split point.
- Working attack assumption: knows model weights and transmission/noise settings; decoder training should account for the applied noise.
- Original RGB image stays on edge. Auxiliary training images from CIFAR-10's TRAIN partition are permitted for an attacker's decoder.
- Evaluate held-out original images from the test partition to avoid test-set leakage.
- Reserve fixed subsets of TRAIN for decoder training/calibration and validation; select noise settings on validation, then report frozen settings on TEST. Week 1 uses TEST only for baseline reporting.
- Outside scope: external packet interceptors, adversarial clients, formal differential privacy.
- Since the server produces the classification label, class-label inference is not a primary privacy target.

## Network and utility metrics
- Utility: top-1 test accuracy, percentage-point drop against the no-noise reference.
- Network: transmitted tensor payload bytes (FP32/FP16), serializing overhead and real total bytes later (Week 2); report raw 8-bit RGB baseline as 3072 bytes/image.
- Timing: Week 2, include edge/cloud compute, serialization and p50/p95 end-to-end latency. GPU timing requires explicit synchronization.
- Privacy: Week 3-4, SSIM, PSNR, visually audited reconstruction, including an attacker trained with knowledge of noise.
- FP16 is TRANSMISSION only: convert incoming activation to FP32 for FP32 cloud layers.

## Noise pilot (Week 3)
- Use Gaussian noise with standard deviation alpha times the fixed per-pool activation standard deviation estimated from 512 calibration images in TRAIN. Apply noise before casting to the wire dtype.
- The 2,048-image utility validation pilot measured six relative levels and selected **0, 0.05, 0.20, and 0.50**. The worst validation drop at 0.50 was 0.44 percentage points. The frozen classifier's clean accuracy was 100% on this TRAIN-derived subset.
- The reconstruction decoder handles all five pool shapes, including Pool 5's 512 × 1 × 1 input. Use the saved partitions and training settings for reproduction. [Privacy methodology](methodology/vgg_reconstruction.md)

## Scope
Do not add additional architectures, datasets, modalities, INT8, or multiple attacker families before completing the core experiments.

## Open decisions
- Checkpoint provenance/hash and measured accuracy are recorded in `results/vgg/baseline/provenance.json` and `results/vgg/baseline/baseline.json` after evaluation.
- Decide on edge/cloud runtime placement for timing before Week 2.
- Confirm max GPU hours and when the T4 is accessible to each member.
