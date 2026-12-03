# AI assistance disclosure

Codex assisted with implementation and review of the VGG baseline, HTTP benchmark, reconstruction pilot, evidence correction, robustness workflows, ViT notebooks, analysis, report, presentation and dashboard. It also assisted with repository organization, documentation, build scripts and verification. Public pretrained weights and CIFAR-10 were used; measured results are stored in `results/`. Synthetic protocol checks are distinguished from pretrained evaluations.

For the mean-image correction, Codex recomputed the control using the saved decoder TRAIN indices and preserved the classifier and decoder measurements. Document and dashboard revisions used saved experimental evidence rather than new model training. The local cleanup removed superseded planning material and unused presentation builders, updated descriptive experiment names and metadata paths, and rebuilt publication copies.

Claude (Anthropic) assisted on the `extension-artic` branch with extension planning, code, tests, the network testbed, result analysis and documentation. Dev ran experiments on his MacBook and the course T4.

The team remains responsible for reviewing code, citations, assumptions, numerical claims and this disclosure against the course policy. Automated checks do not establish independent teammate reproduction, presentation rehearsal or native PowerPoint review. Git history and the [contribution record](contributions.md) provide attribution; AI assistance must not be represented as independent human validation.
