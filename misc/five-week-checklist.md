# SplitNet: five-week group checklist

Use this as the group's progress tracker. Check an item only after its result or document is saved in the repository and reviewed. Add a link to the relevant result, commit, or pull request when completing a task. Weeks are relative to the team's actual start; confirm the course submission date together.

The experiment uses CIFAR-10, VGG11-BN, all five max-pooling layers, FP32/FP16 transmission, calibrated Gaussian noise, and a reconstruction attacker representing the cloud provider. The working budget is **40 combined team-hours**, with experiments finished by the end of Week 4 and Week 5 reserved for final delivery.

## Suggested responsibilities

Confirm these assignments as a group. Budget figures below are combined person-hours, not hours per member.

| Member | Main responsibility | Paper responsibility |
| --- | --- | --- |
| Soaiba | Evaluation design, accuracy, integration, analysis | Related work, Results, Discussion |
| Anoushka | Model splitting, edge/cloud pipeline, serialization, networking | System Architecture, Implementation, network results |
| Dev | Reconstruction attacks, noise experiments, automation, figures | Threat Model, privacy methodology, reconstruction results |
| Everyone | Review, reproduction, scope decisions, presentation | Edit and approve the final paper |

## Week 1 — Baseline and experimental design (7 hours)

**Goal:** establish a reproducible reference before adding networking or noise.

- [x] Add model/split code, dependencies, tests, and reproduction instructions. [Code](../src/splitnet/) · [Setup guide](teammate-setup.md)
- [x] Load the original pretrained checkpoint and record its SHA256 and download source. [Provenance](../results/week1_provenance.json)
- [x] Evaluate all 10,000 CIFAR-10 test images: **92.39% accuracy**. [Baseline](../results/week1_baseline.json)
- [x] Verify clean logits at all five max-pooling splits against unsplit inference across every evaluated batch. [Results](../results/week1_summary.md)
- [x] Measure activation shapes, FP32/FP16 bytes, and FP16 accuracy/prediction changes. [Results table](../results/week1_summary.md)
- [x] Draft Introduction, Related Work, Threat Model, and Experimental Setup text. [Initial draft](../report/week1-draft.md)
- [ ] **Everyone:** install the project and run the tests; have a second teammate reproduce the full baseline and record their environment/results.
- [ ] **Everyone:** review and agree on threat model, train/validation/test separation, split choices, metrics, and the two-percentage-point accuracy budget. [Decision log](decisions.md)
- [ ] **Everyone:** confirm the submission date, owner assignments, shared T4 access, and Week 2 client/server placement.

**Complete when:** the measured baseline is reviewed and reproduced by another teammate, and the group agrees on the experimental setup. The technical baseline is complete on Anoushka's machine; team review remains open. See the [detailed Week 1 plan](week1-plan.md).

## Week 2 — Edge/cloud system and network baselines (7 hours)

**Goal:** make inference work over HTTP and measure its actual costs.

- [x] Implement the FastAPI cloud endpoint and edge client using the verified split model. [Server](../src/splitnet/server.py) · [Client](../src/splitnet/client.py)
- [x] Transmit FP32/FP16 activations with explicit shape and dtype metadata. Restore received FP16 activations to FP32 for cloud computation. [Wire format](../src/splitnet/transport.py)
- [x] Verify HTTP predictions against local references at all five splits and both precisions on 257 test images, including a final partial batch. [Results](../results/week2_summary.md)
- [x] Log tensor bytes, serialized request body bytes, and response body bytes separately. [Body size table](../results/week2_summary.md#correctness-and-http-body-sizes)
- [x] Instrument edge compute, serialization and deserialization, cloud compute, and end-to-end latency. Synchronize timed CUDA stages when selected. [Benchmark JSON](../results/week2_baseline.json)
- [x] Compare full local inference, raw image upload, and clean split inference on the same evaluation images. [Results](../results/week2_summary.md)
- [x] Benchmark unshaped loopback and three reproducible emulated profiles. Record rate, added RTT, placement, batch size, warm-up, p50, and p95. [Latency table](../results/week2_summary.md#end-to-end-latency)
- [x] Add a repeatable benchmark command and save structured logs with configuration and environment information. [Run instructions](../report/week2-methodology.md#reproduce) · [Request log](../results/week2_baseline.requests.csv)
- [x] Draft the System Architecture and Implementation sections, measurement protocol, and architecture figure. [Report draft](../report/week2-methodology.md)
- [ ] **Another teammate:** follow the run instructions, reproduce the smoke test, and review the results and report draft.

**Status:** the technical benchmark is complete on one laptop. The HTTP exchange used loopback and the three network profiles used added application delays. Teammate reproduction and review remain open.

## Week 3 — Reconstruction attack and noise pilot (9 hours)

**Goal:** verify one credible reconstruction attack before expanding experiments.

- [x] Save disjoint TRAIN partitions for training, calibration, utility validation, decoder tuning, and reconstruction evaluation. Reserve TEST for final reporting. [Partition indices](../results/week3/partitions.json)
- [x] Implement a lightweight decoder for all five activation shapes, including Pool 5's 512 × 1 × 1 tensor. [Decoder](../src/splitnet/privacy.py)
- [x] Train a Pool 1 clean decoder, check tuning loss, and inspect held-out reconstructions. [Examples](../results/week3/pool1_examples.png)
- [x] Implement SSIM and PSNR on RGB in [0, 1] and save reconstruction grids. [Results](../results/week3/summary.md)
- [x] Calibrate Gaussian noise using fixed TRAIN activation statistics per pool and apply it before transmission rounding. [Formula and protocol](../report/week3-privacy-methodology.md)
- [x] Run the utility pilot and select relative levels 0, 0.05, 0.20, and 0.50. [Validation measurements](../results/week3/utility_pilot.csv)
- [x] Train noise-aware decoders and record architecture, data, epochs, seeds, and compute time. [Run manifest](../results/week3/run.json)
- [x] Measure clean and noise-aware reconstruction for all five pools and both precisions on 512 holdout images. [Reconstruction measurements](../results/week3/reconstruction_metrics.csv)
- [x] Draft the privacy methodology, evaluation setup, and preliminary figures. [Report draft](../report/week3-privacy-methodology.md)

**Status:** the local pilot is complete. The results cover all five pools, including 40 reconstruction conditions and five mean-image controls. Week 4 uses frozen settings for final TEST reporting.

## Week 4 — Experiments, analysis, and results freeze (9 hours)

**Goal:** collect the evidence needed for the paper and finish figures.

- [x] **Soaiba + Dev:** freeze configuration choices before final TEST reporting. Measure accuracy for 5 splits × 2 precisions × 4 noise levels (**40 configurations**). [Accuracy sweep](../results/week4/accuracy_sweep.csv) · [Run metadata](../results/week4/run.json)
- [x] **Dev:** evaluate reconstruction at all five splits using selected clean and noisy configurations. Save SSIM, PSNR, examples, and attacker training settings. [Reconstruction metrics](../results/week4/reconstruction_metrics.csv)
- [x] **Anoushka + Dev:** measure serialized bytes for each evaluated configuration and compare against raw RGB upload. [Week 4 summary](../results/week4/summary.md#4-communication--payload-costs)
- [x] **Dev:** merge utility, privacy, bytes, and latency into a results table with configuration/run identifiers, sample counts, seeds, and environment metadata. [Week 4 summary](../results/week4/summary.md)
- [x] **Everyone:** repeat the most important configurations within the compute budget and document variability and missing measurements. [Results summary](../results/week4/summary.md)
- [x] **Soaiba:** identify configurations within two percentage points of the measured clean reference; distinguish comparisons against raw RGB from comparisons against FP32 activations. [Analysis](../results/week4/summary.md#2-accuracy-under-noise-40-configurations-on-test)
- [x] **Dev + Soaiba:** generate accuracy-vs-noise, reconstruction-vs-noise, payload-vs-split, latency-by-profile, and privacy/utility/network trade-off figures. [Figures](../results/week4/figures/)
- [x] **Soaiba + Dev, with everyone reviewing:** draft Results and evidence-based interpretation; keep unsuccessful configurations and limitations visible. [Results draft](../report/week4-results-draft.md)
- [x] **Everyone:** review all tables/figures and **freeze experiments and results by the end of Week 4**.

**Status:** The final TEST experiments and results freeze are complete. Evaluated 40 accuracy configurations on 10,000 CIFAR-10 TEST images and reconstruction on 512 held-out TEST images on a T4 GPU. All 40 configurations meet the 2.0 pp accuracy budget. All four publication figures and the paper Results draft are saved in the repository.

**Complete when:** saved logs support every figure and numerical claim in a first Results draft. A defensible negative result is acceptable; achieving the proposal's privacy/byte/accuracy target is an outcome to test.

## Week 5 — Paper, dashboard, and presentation (8 hours)

**Goal:** deliver a coherent paper and reproducible project using the frozen evidence.

- [ ] **Soaiba:** finalize Discussion and limitations: one model/dataset, empirical reconstruction metrics, attack strength, shared compute, and emulated network conditions.
- [ ] **Everyone:** complete Abstract and Conclusion using only measured results; reconcile terminology, units, baselines, and numerical claims throughout.
- [ ] **Everyone:** verify related-work citations and distinguish the implemented Gaussian intervention from Shredder's learned-noise method; avoid unsupported formal privacy claims.
- [ ] **Everyone:** integrate and edit the LaTeX report in Overleaf; export source, bibliography, figures, and compiled `report.pdf` into `report/`.
- [ ] **Everyone:** verify the report compiles independently and the PDF's tables, figures, captions, and references are readable.
- [ ] **Dev + Anoushka:** update the dashboard with measured results, captions, limitations, and links; verify the GitHub Pages deployment.
- [ ] **Everyone:** prepare presentation source and PDF in `slides/`; assign speakers and rehearse the demo/presentation.
- [ ] **A teammate who did not write the run instructions:** reproduce the documented workflow from a fresh environment and record the outcome.
- [ ] **Everyone:** finalize the README, dependency/run instructions, small results, and AI-assistance disclosure; keep weights, raw data, and secrets excluded from Git.
- [ ] **Everyone:** confirm each member's contribution history and complete the course [submission checklist](../README.md#submission-checklist).

**Complete when:** final report source/PDF, slides, working dashboard, reviewed code/results, and reproduction instructions are all in the repository and ready for submission.

## Weekly group check-in

At the end of each week, update the checkboxes and link evidence. Record unresolved issues and decisions in [decisions.md](decisions.md), assign next actions to a person, and confirm remaining GPU time. Keep the final deadline and results freeze visible. Prioritize one reliable experiment before adding models, datasets, quantizers, or extra attacker families.
