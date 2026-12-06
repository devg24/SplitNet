SplitNet ViT reconstruction evaluation. See run.json for scope and environment.
metrics.csv: higher SSIM/PSNR and lower MSE mean better reconstruction for this attacker.
utility.csv: original frozen classifier on the same TEST reconstruction subset; baseline is 196 tokens.
paired_comparisons.csv: first minus second; paired TEST bootstrap, 2000 resamples, seed 707.
TRAIN holdout is distinct from all original TRAIN partitions. TEST is a separate CIFAR-10 dataset.
Single seed and decoder family; no formal privacy guarantee. No network timings rerun.
