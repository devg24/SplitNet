# SplitNet paper outline — live working document

## Abstract (write in Week 5)
Brief problem, experiment, measured main result, caveats.

## 1. Introduction (start Week 1)
Why raw image upload and intermediate activations pose risks; question and contributions. Make no formal DP claims.

## 2. Related work (start Week 1)
Neurosurgeon, Shredder, model inversion in collaborative inference. Add precise citations later.

## 3. System and threat model (Weeks 1–2)
Honest-but-curious cloud server; raw image retained locally; clear attack assumptions; what is out of scope.

## 4. Methodology (Weeks 1–3)
CIFAR-10 checkpoint/source SHA; data normalization; VGG11-BN; selected pools; transport precision; noise calibration; decoder setup; eval split; metrics; emulated link profiles.

## 5. Results (Week 4)
Week 1 baseline accuracy: 92.39%; payload table and clean split checks: see `../results/week1_summary.md`; measured privacy/accuracy/latency: TODO.

## 6. Discussion / limitations (Week 5)
Trade-offs, failure modes, one model/dataset, empirical privacy only, emulated links, shared T4 variation.

## 7. Conclusion (Week 5)
Only write statements supported by results.
