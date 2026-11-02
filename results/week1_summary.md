# Week 1 measured results

Evaluated on November 2, 2026 using the real pretrained checkpoint and all 10,000 CIFAR-10 test images on CPU. No activation noise was added.

Clean full-model accuracy: **92.39%** (9,239/10,000).

| Split | FP32 accuracy | FP16 transmission accuracy | FP16 prediction changes vs. full model | FP32 bytes/image | FP16 bytes/image |
| --- | ---: | ---: | ---: | ---: | ---: |
| pool1 | 92.39% | 92.39% | 0 | 65,536 | 32,768 |
| pool3 | 92.39% | 92.39% | 0 | 16,384 | 8,192 |
| pool5 | 92.39% | 92.39% | 0 | 2,048 | 1,024 |

At all three splits, clean logits passed the all-image comparison with rtol=atol=1e-6. Maximum absolute clean logit difference was 0.0. FP32 prediction disagreements: 0 across the three comparisons. Maximum FP16 logit differences are recorded per split in the JSON.

FP16 means activation cast to float16 and restored to float32 before cloud computation. Bytes are tensor payload only, excluding serialization, HTTP headers, and network framing. Against a raw RGB image (3,072 bytes), Pool 5 FP16 is 66.67% smaller; Pools 1 and 3 are larger than raw RGB. FP16 halves bytes relative to FP32 at each split.

Checkpoint SHA256: `b92b952ecd5337b132bbdd668e25974308e7733e9b4cb2fa8677591d21d5c0d1`.

Model parameters: 28,149,514. Python 3.11.4, PyTorch 2.15.0, TorchVision 0.29.2, batch size 128, seed 0. Full evaluation took 79.7 seconds locally; this is correctness/accuracy evaluation runtime, not end-to-end network latency.

## Reproduce

From the repository root, with the checkpoint and data in their documented locations:

```bash
source .venv/bin/activate
python -m pytest -q
python -m splitnet.week1 --output results/week1_baseline.json
```

For a new environment, use the README installation steps. `results/week1_environment.txt` records exact installed package versions (the local project is installed separately with `pip install -e ".[dev]"`). `results/week1_provenance.json` records download locations and checksums. The author's Box weights link returned 404; the checkpoint came from the author's Google Drive backup. CIFAR-10 came from the MIT course mirror and passed TorchVision's canonical archive MD5 and individual file checks.

## Interpretation and remaining work

The Week 1 model correctness and accuracy checks are complete on this machine. These results do not measure reconstruction privacy, serialization overhead, or network latency. They establish a reference for those experiments. The full 10,000-image baseline includes the last partial batch; the upstream evaluation loader uses drop_last=True, so tiny differences from the source's reported 92.39% need not imply a model error.

All three automated tests passed, including a multi-batch accounting test with a final partial batch. Team review, a second-machine reproduction, confirmation of compute access, and agreement on deployment placement remain human/team tasks. Initial paper text is in `report/week1-draft.md`; it needs team review and later transfer to the final LaTeX report.
