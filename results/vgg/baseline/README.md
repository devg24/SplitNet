# Week 1 measured results

The original run covered Pools 1, 3, and 5. On November 9, 2026, we reran the full evaluation at all five max-pooling layers on CPU using the same pretrained checkpoint. The run used all 10,000 CIFAR-10 test images and clean activations.

Clean full-model accuracy was **92.39%** (9,239/10,000).

| Split | Activation shape | FP32 accuracy | FP16 transmission accuracy | FP16 prediction changes vs. full model | FP32 bytes/image | FP16 bytes/image |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pool 1 | 64 × 16 × 16 | 92.39% | 92.39% | 0 | 65,536 | 32,768 |
| Pool 2 | 128 × 8 × 8 | 92.39% | 92.40% | 1 | 32,768 | 16,384 |
| Pool 3 | 256 × 4 × 4 | 92.39% | 92.39% | 0 | 16,384 | 8,192 |
| Pool 4 | 512 × 2 × 2 | 92.39% | 92.39% | 0 | 8,192 | 4,096 |
| Pool 5 | 512 × 1 × 1 | 92.39% | 92.39% | 0 | 2,048 | 1,024 |

At all five splits, clean logits passed the comparison with rtol=atol=1e-6 across all batches. The maximum absolute clean logit difference was 0.0 and there were zero clean prediction disagreements. Maximum FP16 logit differences and prediction counts for each split are in the [baseline JSON](baseline.json).

FP16 casts the activation to float16 before transmission and restores float32 before cloud computation. Tensor payload sizes exclude serialization, HTTP headers, and network framing. Pool 5 FP16 uses 1,024 bytes per image, 66.67% less than the raw RGB baseline of 3,072 bytes. FP16 halves activation payload at each split.

Checkpoint SHA256 is `b92b952ecd5337b132bbdd668e25974308e7733e9b4cb2fa8677591d21d5c0d1`.

The model has 28,149,514 parameters. This CPU run used Python 3.11.4, PyTorch 2.15.0, TorchVision 0.29.2, batch size 128, and seed 0. Full evaluation took 115.9 seconds.

## Reproduce

From the repository root, with the checkpoint and data in their documented locations:

```bash
source .venv/bin/activate
python -m pytest -q
python -m splitnet.experiments.vgg_baseline --output results/vgg/baseline/baseline.json
```

For a new environment, use the README installation steps. `results/vgg/baseline/environment.txt` records exact installed package versions (the local project is installed separately with `pip install -e ".[dev]"`). `results/vgg/baseline/provenance.json` records download locations and checksums. The author's Box weights link returned 404; the checkpoint came from the author's Google Drive backup. CIFAR-10 came from the MIT course mirror and passed TorchVision's canonical archive MD5 and individual file checks.

## Interpretation and remaining work

The Week 1 model correctness and accuracy checks are complete on this machine. These results do not measure reconstruction privacy, serialization overhead, or network latency. They establish a reference for those experiments. The full 10,000-image baseline includes the last partial batch; the upstream evaluation loader uses drop_last=True, so tiny differences from the source's reported 92.39% need not imply a model error.

All three automated tests passed, including a multi-batch accounting test with a final partial batch. Team review, a second-machine reproduction, confirmation of compute access, and agreement on deployment placement remain human/team tasks. Initial paper text is in `misc/archive/report_drafts/week1.md`; it needs team review and later transfer to the final LaTeX report.
