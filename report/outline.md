# SplitNet paper outline — live working document

## Abstract (write in Week 5)
Brief problem, experiment, measured main result, caveats.

## 1. Introduction (start Week 1)
Why raw image upload and intermediate activations pose risks; question and contributions. Make no formal DP claims.

## 2. Related work (start Week 1)
Neurosurgeon, Shredder, model inversion in collaborative inference. Add precise citations later.

## 3. System and threat model (Weeks 1–2)
Honest-but-curious cloud server; raw image retained locally; clear attack assumptions; what is out of scope.
The [Week 2 architecture and measurement draft](week2-methodology.md) includes the pipeline figure, wire format, baselines, and benchmark settings.

## 4. Methodology (Weeks 1–3)
CIFAR-10 checkpoint/source SHA; data normalization; VGG11-BN; selected pools; transport precision; noise calibration; decoder setup; eval split; metrics; emulated link profiles.
The [Week 3 privacy methodology](week3-privacy-methodology.md) describes the TRAIN partitions, pilot selection rule, decoder training, and reconstruction metrics.

## 5. Results (Week 4)
Week 1 measured 92.39% full-test accuracy. The [Week 1 summary](../results/week1_summary.md) has the tensor payload table and clean split checks. The [Week 2 summary](../results/week2_summary.md) has HTTP verification, body sizes, and latency under controlled profiles. The [Week 3 pilot](../results/week3/summary.md) has TRAIN-derived utility validation and held-out reconstruction metrics. Final TEST experiments are planned for Week 4.

## 6. Discussion / limitations (Week 5)
Trade-offs, failure modes, one model/dataset, empirical privacy only, emulated links, shared T4 variation.

## 7. Conclusion (Week 5)
Only write statements supported by results.
