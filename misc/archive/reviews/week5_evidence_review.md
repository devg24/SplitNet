# Week 5 control correction and evidence review

Reviewed November 23, 2026 against main at `c5a2324c72701dd53a6a137e6aae8baab5d77831`.

## Completed corrections

1. The Week 4 runner now loads the exact 4,096 Week 3 `decoder_train` TRAIN indices to construct the mean-image control. Reconstruction requires an explicit fixed mean rather than fitting it from TEST input. A regression check verifies TRAIN-only selection and control independence from TEST images.
2. `python -m splitnet.analysis.correct_control` recomputed the fixed control on the same first 512 TEST images. It first reproduced the old TEST-mean metrics within 2e-6 as a dataset/procedure check. Corrected metrics are MSE 0.0627356693148613, PSNR 12.651620864868164 dB, SSIM 0.13411876559257507. Exactly five control rows changed. The 40 decoder rows and full accuracy CSV were preserved. Original control rows/hashes are in `results/vgg/main/control_correction.json`; Git's original commit retains the original files. The correction environment is CPU/Python 3.14.6/PyTorch 2.15.0; it is separate from the original CUDA run.
3. Results prose now restricts conclusions to the measured decoder, dataset, seed, and training budget. One-image accuracy increases have no established explanation. The Week 4 runner saves correct counts and does not establish logit equivalence from those counts alone. Alpha 0.20 and 0.50 accuracies are reported separately. Clean and noise-aware decoders have separately trained weights; only positive levels share noise-aware weights.
4. `combined_results.csv` contains 40 joined utility/reconstruction conditions. Its latency columns are explicitly clean Week 2 references. No noisy HTTP measurement is inferred from a clean timing. `latency_summary.csv` contains 45 case/profile rows (4,500 observations including full local). `evidence_audit.json` records source hashes and measured scope. The plot generator now emits a fifth figure, `latency_by_profile.png`, with clean p50 bars and p95 markers. Reconstruction reference lines and captions use the TRAIN control; SSIM labels identify the evaluated decoder rather than equating a score with guaranteed privacy.

## Evidence review

| Item | Verified scope | Remaining action |
| --- | --- | --- |
| Final TEST accuracy | 40 configurations, 10,000 images each, seed 404 | Independent seed variability not established |
| Reconstruction | 40 decoder conditions plus five corrected controls, 512 TEST images | Other attacker families/budgets not evaluated |
| Repeated runs | One final seed in tracked manifests/history | Repeat if desired; otherwise retain single-seed limitation |
| Slurm files | One failed import traceback and one empty error file | Neither demonstrates an independent successful repeat |
| Combined results | New 40-condition table with sources and clean latency references | Keep source distinctions in final outputs |
| Latency | Week 2 laptop CPU, clean HTTP only; loopback/application delay emulation | Positive-noise HTTP timing not measured |
| Final figures | Five PNGs, including the new latency comparison | Team visual review remains open |
| Reconstruction examples | Week 3 grids show TRAIN holdout | TEST decoder grids pending original frozen weights |
| Team review/reproduction | No saved independent sign-off found | Teammate must run and record reproduction/review |

No per-image predictions, repeated-seed error bars, statistical-equivalence claims, or formal privacy guarantees have been inferred from aggregate measurements. Mean-control uncertainty was not estimated. One control image is shared across all pools by design.

## Frozen-weight TEST examples: remaining dependency

This checkout does not contain `checkpoints/vgg11_bn.pt` or the ten `checkpoints/week3/pool*_clean.pt` / `pool*_noise_aware.pt` files. These are ignored by Git. The handoff identifies Anoushka as holding the original decoders. Generating or retraining replacement weights would not reproduce those exact saved attacker rows, so no substitute grids were labeled as final TEST reconstructions.

Once the original files are available, generate the first four TEST previews without overwriting reference results:

```bash
python -m splitnet.experiments.vgg_sweep --output results/tmp/week5_test_previews --max-samples 4 --recon-count 4
```

Install Pillow before this command if it is absent (`python -m pip install pillow`). The runner labels originals as TEST and the control as TRAIN. Copy only the resulting `pool*_examples.png` files into `results/vgg/main/`, with captions identifying TEST indices 0–3 and alpha 0.50. This four-image run is for illustration, not a replacement for the 512-image quantitative reconstruction evaluation. Rerun `python -m splitnet.analysis.evidence` after adding the grids so the audit inventory reflects their presence.

## Reproduce the correction without any model weights

```bash
python -m splitnet.analysis.correct_control --results-dir results/vgg/main
python -m splitnet.analysis.evidence
python -m splitnet.analysis.figures
python -m pytest -q
```

The correction command downloads/loads the canonical CIFAR-10 archive through the existing loader, using its MD5 verification. It rejects mismatched pre-correction metrics or mismatched existing correction provenance. Re-running it verifies the fixed control and leaves already-corrected files unchanged. To try the original correction independently, check out the original Week 4 CSV/run files into a temporary results folder and pass that folder with `--results-dir`.

## Validation recorded for this change

- 13 tests passed in the isolated laptop environment, including TRAIN-only control construction, fixed-control independence from TEST inputs, saved-source join coverage, and rejection of duplicate/mismatched sources.
- Re-running the control correction independently recomputed the same metrics and changed no files.
- Compared with the original Git snapshot: exactly five mean rows differ, all 40 decoder rows are identical, and the accuracy CSV is byte-for-byte identical.
- Generated latency and reconstruction plots were visually inspected for labels/layout; group review remains open.
