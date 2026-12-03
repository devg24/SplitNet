# VGG reconstruction methodology

## Research question and threat model

Can the cloud reconstruct the original CIFAR-10 image from the activation it receives? We model an honest-but-curious cloud that knows the pretrained VGG11-BN weights, split point, transmission precision, and noise settings. The decoder trains on auxiliary activation/image pairs from the CIFAR-10 training partition. At evaluation it sees the received activation and the configured relative noise level. The original image is available to the evaluator for scoring.

This experiment measures reconstruction quality under a specified decoder family and training budget. The protocol evaluates a clean decoder and a separate noise-aware decoder at each of the five max-pooling layers. Noise is applied in the local simulation of the wire representation. The clean HTTP benchmark remains the reference for network performance.

## Data and calibration

The recorded run shuffles the 50,000 CIFAR-10 TRAIN indices with seed 303 and stores the exact assignments in [partitions.json](../../results/vgg/pilot/partitions.json). The subsets are disjoint.

| Role | Images | Use |
| --- | ---: | --- |
| Decoder training | 4,096 | Fit decoder weights and compute a mean-image control |
| Activation calibration | 512 | Estimate a fixed scalar activation standard deviation for each pool |
| Utility validation | 2,048 | Select the four noise levels using classification accuracy |
| Decoder tuning | 256 | Select the epoch with the lowest validation MSE |
| Reconstruction holdout | 512 | Measure reconstruction and select fixed examples by saved index |

The remaining TRAIN images are unused in this run. CIFAR-10 TEST remains reserved for the full TEST evaluation experiment. Feature extraction uses the baseline evaluation checkpoint and its preprocessing. Reconstruction targets are the original RGB images scaled to [0, 1]. The model stays frozen while the decoders train.

Let `s_p` be the population standard deviation across all images, channels, and spatial positions of the calibration activations at pool `p`. For each activation `a`, form `a + alpha * s_p * z`, where each element of `z` is sampled from a standard normal. Cast the result to the selected transmission dtype and restore FP32 before cloud or decoder computation. Calibrate `s_p` once on the fixed calibration subset. The utility pilot and reconstruction evaluation share draws across noise levels and precisions within each pool and batch to make the comparisons paired. Training uses fresh draws for noisy batches.

## Select noise levels on validation data

The pilot measures relative noise levels 0, 0.05, 0.10, 0.20, 0.30, and 0.50 at all five pools and both transmission precisions. The wider grid gives the team room to choose three positive levels after measuring the original candidates. A positive level is eligible if its worst accuracy drop across the ten pool/precision configurations is at most 2 percentage points against the full-local model evaluated on the same 2,048 images. Take zero plus the smallest, middle (upper middle for an even count), and largest eligible positive levels. [Per-case utility pilot](../../results/vgg/pilot/utility_pilot.csv)

The frozen classifier scored 100% on this TRAIN-derived validation subset, whose images may have been seen during checkpoint training. The pilot selects perturbation strengths and compares each setting against the same clean reference. full TEST evaluation will measure accuracy on CIFAR-10 TEST against the 92.39% clean test baseline.

## Decoder training and scoring

Each pool gets the same convolutional decoder design with a shape-specific input projection. A 1 × 1 convolution projects the activation and a constant channel holding the known relative noise level. Pixel shuffle expands deep inputs to at least 4 × 4. Convolution, pixel shuffle, and ReLU blocks then double the spatial resolution to 32 × 32. A final convolution and sigmoid yield three RGB channels in [0, 1]. The width is 24 channels. The Pool 5 projection uses the 512 × 1 × 1 feature tensor directly.

Train both decoders with Adam at learning rate 0.001 for eight epochs, using batches of 64 and MSE on RGB pixels. Use identical initialization and shuffle seeds for the two decoders at each pool. The clean decoder cycles through FP32 and FP16 with zero noise. The noise-aware decoder cycles through every positive selected level and both precisions. Select each decoder's weights by MSE on the tuning subset, averaged across that decoder's training conditions with fixed validation draws. Save the training history and selected epoch in [run.json](../../results/vgg/pilot/run.json). The single model per pool and noise regime shares capacity across precisions.

Report per-image MSE, mean per-image PSNR in dB, and mean per-image SSIM on the 512-image holdout. PSNR uses a peak of 1 and caps perfect matches at 120 dB. SSIM uses an 11 × 11 Gaussian window with sigma 1.5, valid windows, and channel averaging. The reference uses an input-independent mean RGB image computed from decoder TRAIN. The preview grids show the same four fixed holdout indices for all pools. Higher SSIM and PSNR indicate more faithful recovery under the evaluated conditions. [SSIM reference](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf)

## Reproduce and interpret

From the repository root with the project environment active and the CIFAR-10 checkpoint installed:

```bash
python -m pip install -e ".[network]"
python -m splitnet.experiments.vgg_pilot --output results/tmp/vgg_pilot_repro --decoder-dir checkpoints/vgg_reconstruction_repro
```

The recorded run used four CPU threads. The command also accepts `--device cuda` for a working CUDA PyTorch environment. The saved configuration, seeds, partitions, training histories, and selected epochs accompany the outputs. Decoder weights are saved under the ignored `checkpoints/vgg_reconstruction/` directory in the reference run. See the [reconstruction pilot summary](../../results/vgg/pilot/summary.md) and the [setup guide](../guides/setup.md).

The holdout uses disjoint TRAIN examples, so these results are a pilot for the final TEST evaluation. The measured reconstruction quality depends on the selected decoder family, one training seed per pool, the training set size, and the number of epochs. These measurements do not establish formal differential privacy or rule out stronger reconstruction methods.
