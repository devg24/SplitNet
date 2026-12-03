# Research decisions

## Question and scope

The project compares what an edge device sends to a cloud image classifier: VGG activations at five depths, ViT patch tokens at a fixed block-6 boundary, and token budgets selected under changing network conditions. The dataset is CIFAR-10. Reconstruction quality and gallery identification are empirical attack measurements, not formal privacy guarantees.

## VGG representations

Use the CIFAR-10 VGG11-BN checkpoint and normalization recorded in the [baseline evidence](../results/vgg/baseline/README.md). Splits follow feature indices 3, 7, 14, 21 and 28. FP16 changes transmission precision; cloud layers operate in FP32. Gaussian noise has standard deviation alpha times a fixed per-pool activation scale calibrated on TRAIN.

The pilot selected alpha values 0, 0.05, 0.20 and 0.50 on a TRAIN-derived validation subset. The final evaluation uses 10,000 TEST images for classification and 512 TEST images for reconstruction. Later experiments extend attacker duration, compare global and predicted-class mean controls, test additional noise seeds, and evaluate image re-identification. Noise ceilings read from TEST are exploratory frontiers, not independently validated settings.

## ViT representations

The DeiT-Tiny backbone is frozen, with a fitted CIFAR-10 head. Block 6 of 12 is the only evaluated split; it is a midpoint starting point, not an optimized boundary. Cosine bipartite averaging reduces patch tokens while preserving CLS. FP16 token transmission is compared at budgets 196, 147, 98 and 49. Reconstruction duration and identification are evaluated separately from classification.

## Networking

The clean VGG HTTP reference uses application delays over loopback. The packet-shaped testbed measures fixed and adaptive budgets with a 100 ms deadline. Live CPU inference, static T4 compute substitution and T4 replay are reported separately. Confidence thresholds are selected using TRAIN validation. See the original [network preregistration](methodology/network_preregistration.md) for hypotheses and amendments.

## Threat model

The intended cloud recipient can inspect decrypted representations and knows the model and transmission settings. Reconstruction decoders use auxiliary TRAIN images and are evaluated on disjoint images. The cloud already produces the classification label. External interceptors, malicious clients and differential privacy are outside scope.
