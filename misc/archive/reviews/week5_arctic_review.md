# SplitNet Week 5 review and Arctic presentation notes

Reviewed November 24, 2026. Repository snapshot 220c56b.

## Review outcome

The Week 5 work contains a six-page report with self-contained LaTeX source, a 13-slide presentation with Beamer source and rehearsal notes, a populated dashboard, downloadable source ZIPs, a corrected TRAIN-derived reconstruction control, a joined evidence table, and a latency figure.

Independent checks performed for this review passed all 13 tests and the release validator. Recomputed the corrected control from the original TRAIN indices and obtained the saved 0.1341188 SSIM and 12.6516209 dB PSNR. Verified source-file hashes, all accuracy counts and percentage-point calculations, and all 45 latency p50/p95 summaries against the original 4,500 observations. Compared the Week 4 original snapshot with the corrected version: accuracy bytes and all 40 decoder result rows are preserved. Exactly the mean-control rows were corrected. The rendered report and slides show readable layouts without visible clipping in the page overview.

The new report correctly distinguishes TEST versus TRAIN measurements, single-seed evidence, clean HTTP latency versus noisy classification/reconstruction, tensor versus HTTP body bytes, and laptop CPU versus T4 execution. It replaces the original universal privacy and optimality claims with claims about the measured attacker and testbed.

## Remaining limitations and presentation preparation

- The final evaluation documents one seed. The project has no repeated-seed confirmation or measured confidence intervals.
- Positive-noise HTTP latency has not been measured. Week 2 timings describe clean activations.
- The dashboard uses Week 3 TRAIN-holdout reconstruction images and labels them accordingly. Final TEST grids remain absent from the published artifacts. Original model/decoder files are available on Anoushka's machine and can generate those grids if needed.
- The receiving agent lacked those weights during its Week 5 work. Its synthetic HTTP smoke is explicitly labeled synthetic and should remain separate from pretrained utility evidence.
- The report is six pages and the deck has 11 core plus two appendix slides. The rehearsal assumes ten minutes. Confirm the course limits and speaker assignments with the group.
- Report page six holds the latency figure with considerable whitespace. This is a formatting refinement if a tighter paper is desired.
- Dashboard data, bundled PDFs, and local assets passed validation. This review did not independently exercise the live site in a browser.
- The source archives are self-contained. Independent fresh source-build verification was initiated during this review; see the accompanying chat for its completion status.

## Arctic Inference, the professor's confirmed reference

The relevant paper is *Arctic Inference with Shift Parallelism: Fast and Efficient Open Source Inference System for Enterprise AI*, Rajbhandari et al., 2025. The author implementation extends vLLM for LLM serving. Its central strategy switches tensor parallelism for small batches and sequence parallelism for large batches, with compatible KV-cache layouts. The system also combines speculative decoding, SwiftKV, and embedding-serving optimizations. [Paper](https://arxiv.org/html/2507.11830v1) · [Author repository](https://github.com/snowflakedb/ArcticInference)

The transferable principle for SplitNet is condition-dependent execution placement. Arctic responds to traffic and batch size. SplitNet measures partition choices under link profiles and observes both latency and reconstruction. A split that is appealing for one objective or profile can be less appealing for another. This is a conceptual comparison across different workloads and hardware. Our existing code has no Arctic dependency, tensor/sequence-parallel switching, or dynamic split controller.

## A small analysis performed for this review

I re-ranked the existing clean HTTP split configurations by measured median latency separately for each link profile. Candidates were the ten split/precision cases. Raw upload and full-local inference were excluded from this particular comparison. This was a retrospective lookup in saved observations. It ran no additional inference and imposed no SSIM constraint.

| Profile | Lowest saved split p50 | Median latency | TEST clean reconstruction SSIM for that split/precision |
| --- | --- | ---: | ---: |
| Unshaped loopback | Pool 1 FP16 | 7.52 ms | 0.918 |
| LAN-like | Pool 5 FP16 | 9.19 ms | 0.146 |
| Bandwidth-limited | Pool 5 FP16 | 38.29 ms | 0.146 |
| High-latency | Pool 3 FP32 | 101.05 ms | 0.387 |

The SSIM column uses the separate Week 4 frozen-decoder TEST evaluation. It is contextual evidence, rather than a privacy observation from the timed HTTP requests. These choices are in-sample minima from one run. Scheduling variability, different compute costs, and added sleep delays affect the values. A runtime selector would need fresh held-out timing runs, switching-cost measurements, and edge-compute/privacy constraints before its benefit could be reported.

## Suggested presentation addition

Slide title: Connection to Arctic Inference

- Arctic adapts parallel execution to changing batch size and traffic.
- SplitNet measures how partition placement, precision, and link conditions affect latency and reconstruction.
- A retrospective comparison found different latency-minimizing splits across profiles, motivating a link-aware selector with a reconstruction constraint.
- Runtime switching and its overhead remain future experiments.

Suggested spoken wording:

“Following your suggestion, we reviewed Arctic Inference's Shift Parallelism. Its adaptive execution principle led us to examine whether the lowest-latency split changes with link conditions. In a retrospective analysis of our clean HTTP measurements, Pool 1 FP16 had the lowest split latency on loopback, while Pool 5 FP16 was fastest under the LAN-like and bandwidth-limited profiles. Pool 1 also had much higher reconstruction quality under our attacker. This motivates a runtime split selector that jointly considers link conditions, edge compute, and a reconstruction constraint. Our current results are fixed-configuration measurements and retrospective analysis.”

Describe this as a new analysis after reviewing Arctic. The existing experiments preceded that review. “Implemented Arctic,” “reproduced Shift Parallelism,” and “demonstrated adaptive speedups” would require additional implementation and measurements.

A substantive next experiment would profile eligible splits on calibration requests, choose a split with explicit utility and reconstruction criteria, then evaluate the chosen policy on a new sequence of requests with changing link conditions. Compare it with fixed-split baselines, including reconfiguration overhead. Document the validation protocol and criteria before measuring policy performance. This is an optional extension for the group to scope against presentation time.

## Sources in this repository

- results/vgg/main/accuracy_sweep.csv and reconstruction_metrics.csv
- results/vgg/main/control_correction.json and evidence_audit.json
- results/networking/legacy_http/baseline.json and week2_baseline.requests.csv
- results/reproduction/reproduction.md
- report/main.tex and report/report.pdf
- slides/source/main.tex and slides/presentation.pdf
- src/splitnet/tools/validate_release.py, src/splitnet/analysis/correct_control.py, and src/splitnet/analysis/evidence.py

The review and Arctic notes are saved locally in Downloads. The repository's paper, slides, and dashboard were not edited during this review.
