# SplitNet presentation and rehearsal guide

The deck has 11 core slides and two appendix slides. Use the PDFs for presenting and `main.tex` for editing. The following is a **proposed 10-minute plan**, not a confirmed course time limit. Owners are suggestions matching the existing division of work; the group must confirm them.

| Slide | Suggested speaker | Time | Main point |
| --- | --- | ---: | --- |
| 1 | Soaiba | 0:20 | Introduce the measured edge/cloud trade-off |
| 2 | Soaiba | 0:45 | Keeping RGB local does not establish privacy |
| 3 | Anoushka | 0:55 | Trace one image: edge, noise/cast, cloud, attacker |
| 4 | Dev | 0:55 | Five splits, two precisions, four frozen noise levels; separate TRAIN and TEST |
| 5 | Soaiba | 0:50 | All 40 configurations meet the accuracy budget |
| 6 | Dev | 1:10 | Reconstruction falls with depth under this attacker; distinguish trained decoder weights |
| 7 | Dev | 0:55 | Corrected control and empirical scope; no privacy guarantee |
| 8 | Anoushka | 0:50 | Tensor-byte and body-byte reductions are different |
| 9 | Anoushka | 1:00 | Link conditions determine latency; clean CPU benchmark only |
| 10 | Soaiba | 0:55 | Pool 5 is a measured candidate with edge-compute costs |
| 11 | Soaiba | 0:35 | State the takeaways and point to reproducible artifacts |
| Optional dashboard demo | Anoushka | 0:50 | Use the steps below; omit if the confirmed time limit is shorter |

Total including demo: **10:00**. Appendix slides are for questions.

## Demo sequence

1. Open the dashboard's configuration explorer. Start with Pool 5, FP16, alpha 0.50: 92.38%, 0.1453 SSIM, and 1,024 tensor bytes.
2. Switch to Pool 1, FP16, alpha zero. Point out 0.9180 SSIM and payload expansion. Keep the caption that timings are clean references visible.
3. Switch alpha to 0.50: accuracy is 91.03% and reconstruction SSIM is approximately 0.8455. Explain that clean/noise-aware decoders have separately trained weights.
4. Change the timing profile to unshaped loopback. A smaller payload does not guarantee lower end-to-end latency.
5. Download the combined CSV or show the corrected control provenance if asked.

## Questions to prepare

- Why no formal privacy claim? One empirical decoder/training budget cannot exclude other attacks.
- Why not always use Pool 5? Nearly all feature extraction runs on the edge; energy/constrained hardware were not measured.
- Why is the pilot classifier accuracy 100%? That pilot used TRAIN-derived utility data; final utility uses all 10,000 TEST images.
- Does adding noise always improve privacy? The measured differences depend on attacker training, alpha, and split. Clean-to-noisy comparisons change decoder weights.
- How do you know the mean control is independent of TEST? It uses exact saved decoder TRAIN indices and a hashed partition file; only scoring uses TEST.
- Why are images labeled TRAIN holdout? Original frozen weights are missing locally, so pilot examples are shown honestly rather than relabeled as TEST.
- Is 28.2 seconds request latency? No: it is the final evaluation job's elapsed runtime.

## Human completion checklist

- [ ] Confirm the actual course duration and speaker assignments.
- [ ] Run the full presentation with a timer and record the measured time.
- [ ] Check the projector/window size, readable plots, and backup PDFs.
- [ ] Confirm final wording and division of contributions together.

A rehearsal guide is prepared; a live group rehearsal has not been performed by the agent.
