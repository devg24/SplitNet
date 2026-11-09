# SplitNet: five-week group checklist

Use this as the group's progress tracker. Check an item only after its result or document is saved in the repository and reviewed. Add a link to the relevant result, commit, or pull request when completing a task. Weeks are relative to the team's actual start; confirm the course submission date together.

This plan follows the proposal and Project Feedback Analysis: CIFAR-10, VGG11-BN, Pools 1/3/5, FP32/FP16 transmission, calibrated Gaussian noise, and a reconstruction attacker representing the cloud provider. The working budget is **40 combined team-hours**, with experiments finished by the end of Week 4 and Week 5 reserved for final delivery.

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
- [x] Verify Pool 1/3/5 clean logits match unsplit inference across every evaluated batch. [Results](../results/week1_summary.md)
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
- [x] Verify HTTP predictions against local references at all three splits and both precisions on 257 test images, including a final partial batch. [Results](../results/week2_summary.md)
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

- [ ] **Dev + Soaiba:** save deterministic TRAIN partitions for attack training, activation calibration, and validation. Reserve TEST for final reporting.
- [ ] **Dev:** implement a lightweight reconstruction decoder; accommodate the different Pool 1/3/5 activation shapes, including Pool 5's 512 × 1 × 1 tensor.
- [ ] **Dev:** first train and validate one clean-activation decoder at one split; inspect held-out reconstructions and training/validation behavior.
- [ ] **Dev + Soaiba:** implement SSIM and PSNR on a documented image range and normalization; save original/reconstructed image comparisons.
- [ ] **Dev:** add Gaussian noise using a fixed per-split scale calibrated on TRAIN, followed by the selected transmission precision; record the exact formula and seed.
- [ ] **Soaiba:** run a validation accuracy pilot; start with candidate relative noise levels 0, .05, .1, .2 and choose four levels based on utility, including zero.
- [ ] **Dev:** train a noise-aware attacker with the noise/precision settings available to the cloud; document decoder architecture, training data, epochs, seeds, and compute budget.
- [ ] **Dev:** extend the validated attack to additional splits as compute permits; record any reduced scope explicitly.
- [ ] **Dev + Soaiba:** draft Privacy Methodology and evaluation setup, with preliminary reconstruction figures.

**Complete when:** at least one working reconstruction attacker has held-out clean/noisy results and selected noise settings are documented. If attack training is unreliable, narrow the split/configuration scope now; report the limitation rather than treating attacker failure as proof of privacy.

## Week 4 — Experiments, analysis, and results freeze (9 hours)

**Goal:** collect the evidence needed for the paper and finish figures.

- [ ] **Soaiba + Dev:** freeze configuration choices before final TEST reporting; run accuracy for 3 splits × 2 precisions × 4 noise levels (**24 configurations**), or document an agreed scope reduction.
- [ ] **Dev:** evaluate reconstruction on selected configurations with clean and noise-aware attacks; save SSIM, PSNR, examples, and all attacker training settings.
- [ ] **Anoushka:** measure serialized bytes for each evaluated configuration; measure representative configurations across the three network profiles with repeated timings and p50/p95.
- [ ] **Dev:** merge utility, privacy, bytes, and latency into a results table with configuration/run identifiers, sample counts, seeds, and environment metadata.
- [ ] **Everyone:** repeat the most important configurations within the compute budget and document variability and missing measurements.
- [ ] **Soaiba:** identify configurations within two percentage points of the measured clean reference; distinguish comparisons against raw RGB from comparisons against FP32 activations.
- [ ] **Dev + Soaiba:** generate accuracy-vs-noise, reconstruction-vs-noise, payload-vs-split, latency-by-profile, and privacy/utility/network trade-off figures.
- [ ] **Soaiba, with everyone reviewing:** draft Results and evidence-based interpretation; keep unsuccessful configurations and limitations visible.
- [ ] **Everyone:** review all tables/figures and **freeze experiments and results by the end of Week 4**.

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
