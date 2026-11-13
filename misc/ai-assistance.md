# AI assistance disclosure (team review required)

Codex was used to review the project proposal and prior feedback chat, organize the Week 1 plan, extend the baseline evaluation code and tests, retrieve public pretrained weights and CIFAR-10, run local evaluations, and draft methodology and related-work text. Measured values are saved in `results/`; synthetic test results are distinct from pretrained test-set evaluations.

For Week 2, Codex implemented the HTTP inference pipeline and benchmark, ran the correctness and latency checks on the project laptop, and drafted the system architecture and measurement protocol. The benchmark logs distinguish real loopback HTTP measurements from added link emulation.

When the team expanded to all five max-pooling splits, Codex added Pools 2 and 4 to the evaluation and HTTP transport, reran the Week 1 and Week 2 benchmarks, and updated the results and experiment plan.

For Week 3, Codex implemented the data partitions, activation noise pilot, decoder training and reconstruction metrics. It ran the pilot across all five pools and both precisions, and drafted the privacy methodology and results summary.

Team members should review code, citations, assumptions, and paper wording before submission and adapt this disclosure to the course's actual AI-use policy. Teammate review and reproduction are not claimed by this automated run.
