# SplitNet: initial paper text

Working draft. Week 1 establishes correctness and utility; reconstruction and network experiments are planned work. See `results/week1_baseline.json` for measured baseline values when available.

## Introduction

Split inference divides a neural network between an edge device and a cloud server. The edge computes an intermediate representation and sends it to the cloud to complete prediction. This creates a choice between local computation and communication, as explored by Neurosurgeon [1]. Intermediate representations also create an input privacy risk: collaborative inference participants can attempt to reconstruct inputs from the information they receive [3].

SplitNet studies a controlled CIFAR-10/VGG11-BN case: how do split depth, activation transmission precision, and additive Gaussian noise affect reconstruction quality, classification accuracy, and communication cost? Our evaluation target is to identify configurations that reduce reconstruction leakage and payload size while limiting accuracy degradation to two percentage points relative to the measured clean model. Whether such configurations exist is an experimental question.

We first establish a reproducible classification baseline and verify that partitioning preserves model outputs. Subsequent experiments will measure real HTTP transfer costs and evaluate reconstruction attacks on clean and noisy representations. The intended contribution is a reproducible joint measurement of these trade-offs within one model and dataset.

## Related work

Neurosurgeon studies partitioning computation between a mobile device and cloud for system efficiency [1]. It motivates our measurements of compute placement and communication cost; SplitNet adds reconstruction evaluation to this small testbed. Shredder learns additive noise distributions for inference privacy [2]. Our planned Gaussian-noise pilot is a simpler empirical intervention and does not reproduce Shredder's optimization. He et al. demonstrate model inversion attacks against collaborative inference [3], motivating reconstruction as our primary leakage measurement. A weaker trained decoder alone cannot establish that a representation contains no recoverable information.

## System and threat model

The intended cloud server follows the inference protocol but may inspect received activations and attempt to reconstruct the target RGB image. It knows the model architecture, weights, split point, and transformation settings, and can use auxiliary CIFAR-10 training images to train a decoder. The target image is unavailable to the attacker except through the transmitted representation and prediction. Attacker access to model weights is a conservative working assumption for the planned evaluation.

The cloud already produces the classification output, so class prediction by a separate linear probe is not our primary privacy target. Reconstruction metrics will be empirical: SSIM, PSNR, and visual comparisons under a specified decoder training budget, including noise-aware training. We do not claim formal differential privacy or protection against all possible attackers.

## Experimental setup

We use the CIFAR-10 VGG11-BN architecture and pretrained checkpoint distributed by huyvnphan/PyTorch_CIFAR10 [4]. The model has 28,149,514 parameters. Inputs are 32 by 32 RGB images converted to [0,1] and normalized with channel means (0.4914, 0.4822, 0.4465) and standard deviations (0.2471, 0.2435, 0.2616). No augmentation is applied at evaluation. The baseline uses the full 10,000-image test partition without dropping the final partial batch. This can differ slightly from upstream's loader, which drops the final partial batch.

We split immediately after max-pooling layers 1, 3, and 5, corresponding to zero-based feature indices 3, 14, and 28. Their activation shapes per image are 64 by 16 by 16, 256 by 4 by 4, and 512 by 1 by 1. These provide shallow, intermediate, and deep comparisons. FP16 applies to transmission only: received activations are restored to FP32 before cloud inference. Model weights remain fixed and evaluation mode disables dropout and batch-normalization updates.

For every evaluated batch, we compare clean split logits with unsplit logits using absolute and relative tolerances of 1e-6. We record maximum logit differences, prediction disagreements, and top-1 accuracy for clean and FP16 transmission at each split. Checkpoint SHA256, library versions, batch size, platform, and seed are saved with the results.

Payload sizes are tensor element counts multiplied by two or four bytes. They exclude framing and HTTP overhead. The raw uint8 RGB reference is 3,072 bytes per image. FP16 halves activation bytes at each split; this is distinct from reducing bytes relative to raw RGB. Local evaluation runtime is not a network latency result.

For later attack training and noise selection, partition the CIFAR-10 training data into fixed training/calibration and validation subsets; preserve the test set for final reporting. Define per-split noise scales using fixed training-data calibration, select configurations on validation utility, and apply the frozen choices to the test set. Week 1 results do not establish reconstruction privacy or network speedups.

## Sources

[1] Kang et al. *Neurosurgeon: Collaborative Intelligence Between the Cloud and Mobile Edge*. ASPLOS 2017. [Paper](https://www.cl.cam.ac.uk/~ey204/teaching/ACS/R244_2021_2022/papers/kang_asplos_2017.pdf).

[2] Mireshghallah et al. *Shredder: Learning Noise Distributions to Protect Inference Privacy*. ASPLOS 2020. [Paper](https://mktrm.github.io/files/shredder_asplos20.pdf), [DOI](https://doi.org/10.1145/3373376.3378522).

[3] He, Zhang, and Lee. *Model Inversion Attacks Against Collaborative Inference*. ACSAC 2019. [Paper](https://tianweiz07.github.io/Papers/19-acsac.pdf), [DOI](https://doi.org/10.1145/3359789.3359824). This is ACSAC, correcting the CVPR attribution in an older proposal draft.

[4] Huy Phan. *PyTorch_CIFAR10*. [Repository](https://github.com/huyvnphan/PyTorch_CIFAR10), [architecture](https://github.com/huyvnphan/PyTorch_CIFAR10/blob/master/cifar10_models/vgg.py).
