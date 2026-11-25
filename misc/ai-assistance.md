# AI assistance disclosure (team review required)

Codex was used to review the project proposal and prior feedback chat, organize the Week 1 plan, extend the baseline evaluation code and tests, retrieve public pretrained weights and CIFAR-10, run local evaluations, and draft methodology and related-work text. Measured values are saved in `results/`; synthetic test results are distinct from pretrained test-set evaluations.

For Week 2, Codex implemented the HTTP inference pipeline and benchmark, ran the correctness and latency checks on the project laptop, and drafted the system architecture and measurement protocol. The benchmark logs distinguish real loopback HTTP measurements from added link emulation.

When the team expanded to all five max-pooling splits, Codex added Pools 2 and 4 to the evaluation and HTTP transport, reran the Week 1 and Week 2 benchmarks, and updated the results and experiment plan.

For Week 3, Codex implemented the data partitions, activation noise pilot, decoder training and reconstruction metrics. It ran the pilot across all five pools and both precisions, and drafted the privacy methodology and results summary.

Team members should review code, citations, assumptions, and paper wording before submission and adapt this disclosure to the course's actual AI-use policy. Teammate review and reproduction are not claimed by this automated run.

For the Week 5 evidence correction, Codex changed the mean-image control to use the saved Week 3 TRAIN decoder indices, recomputed only the five control rows on the original 512 TEST images, and preserved accuracy and decoder rows. It added provenance metadata, focused regression checks, a combined table, a clean latency figure from saved Week 2 logs, and revised claims/checklist status. The correction was run on laptop CPU, separate from the original GPU evaluation. Independent teammate reproduction, repeated-seed experiments, and frozen-weight TEST decoder grids are not claimed.

For the remaining Week 5 deliverables, Codex assembled the LaTeX paper/bibliography, built a static interactive dashboard from saved CSV/JSON evidence, prepared Beamer slides and a proposed rehearsal guide, updated reproduction instructions, and ran package/tests, HTTP protocol, PDF, and asset checks. Primary related-work papers were consulted to verify their attribution and distinction from this experiment. The dashboard labels Week 3 reconstruction images as TRAIN holdout. Human rehearsal, confirmed course requirements, team Overleaf editing, independent teammate review, and missing frozen-weight TEST image generation are not claimed by this automated work.

## Branch `extension-artic`

Claude (Anthropic) helped with this branch: reviewing the existing work and planning the extension, writing and
debugging code, tests and the network testbed, checking and analyzing results, and drafting documentation.
Experiments were run by Dev on his MacBook and the course T4.
