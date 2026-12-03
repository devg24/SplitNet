# Week 1: establish a trustworthy baseline

Use relative weeks from the team's actual start; older proposal dates are not the current deadline. Working budget from Project Feedback Analysis: about 7 combined person-hours this week, 40 total over five weeks. Owners below are suggested, not confirmed assignments.

## Current state (checked November 2, 2026)

- Three automated tests pass locally.
- Real upstream checkpoint loaded; full CIFAR-10 accuracy is **92.39%** on 10,000 test images.
- The original evaluation covered Pools 1, 3, and 5. The current evaluation covers all five max-pooling layers and records clean split equivalence, FP16 accuracy, prediction disagreements, and payload sizes.
- [Measured results](../../../results/vgg/baseline/README.md), environment, and provenance are saved in `results/`.
- Initial paper paragraphs and verified source links are in `misc/archive/report_drafts/week1.md`.
- Team review, second-machine reproduction, and compute/deployment arrangements remain open.

## Work sequence and ownership

| When | Suggested owner | Work | Evidence to save | Person-hours |
| --- | --- | --- | --- | --- |
| Day 1 | All | Confirm split choices, cloud attacker, reconstruction target, compute access, and paper deadline | Update decisions.md and reserve T4 time for Week 3 | 0.75 total |
| Days 1–2 | Soaiba | Obtain weights; run smoke test and full baseline | JSON, checkpoint hash, environment versions, actual accuracy | 2 |
| Days 2–3 | Anoushka | Review split logic; extend real-data checks across the evaluation batches; record FP16 accuracy and class agreement | Per-split agreement, maximum logit differences, payload table | 2 |
| Days 3–4 | Dev | Draft threat model and experimental setup; start related-work notes with verified citations | Paper paragraphs and decision log | 1.5 |
| Day 5 | All | Reproduce commands on a second machine; review evidence and assign Week 2 work | Reproduction notes and remaining issues | 0.75 total |

## Run the baseline

From the repository root, use the existing environment:

```bash
source .venv/bin/activate
python -m pytest -q
```

Get the original CIFAR-10 `vgg11_bn.pt` using the weights links in
[the upstream repository](https://github.com/huyvnphan/PyTorch_CIFAR10).
The archive contains multiple models; extract the VGG11-BN checkpoint into
`checkpoints/vgg11_bn.pt`. It is excluded from Git.

```bash
python -m splitnet.experiments.vgg_baseline --max-samples 256 --output results/vgg/baseline/smoke.json
python -m splitnet.experiments.vgg_baseline --output results/vgg/baseline/baseline.json
python -m pip freeze --exclude splitnet-coms6998 > results/vgg/baseline/environment.txt
```

The first evaluation downloads CIFAR-10. CPU is sufficient; GPU is optional.
Use the 256-image run only to verify execution. Report the full 10,000-image run
as the baseline. Upstream reports 92.39%; this is a reference value, not your
measured result or an exact pass/fail threshold. Investigate a substantial
discrepancy in checkpoint, normalization, model architecture, and evaluation mode.

## Expected tensor sizes

These are calculated from the tested shapes, per image, with no HTTP or serialization overhead. 1 KiB = 1,024 bytes.

| Split | Activation shape | FP32 bytes | FP16 bytes | FP16 / raw RGB |
| --- | --- | ---: | ---: | ---: |
| Pool 1 | 64 × 16 × 16 | 65,536 | 32,768 | 10.67× |
| Pool 2 | 128 × 8 × 8 | 32,768 | 16,384 | 5.33× |
| Pool 3 | 256 × 4 × 4 | 16,384 | 8,192 | 2.67× |
| Pool 4 | 512 × 2 × 2 | 8,192 | 4,096 | 1.33× |
| Pool 5 | 512 × 1 × 1 | 2,048 | 1,024 | 0.33× |

Raw uint8 CIFAR-10 RGB is 3,072 bytes. FP16 halves activation payload relative
to FP32 at the same split; only Pool 5 here is smaller than raw RGB. This does
not establish a latency improvement or privacy protection. Specify the comparison
baseline whenever reporting the proposal's 50% byte-reduction target.

## Decisions to carry forward from feedback

- Cloud provider observes the activations it receives and may reconstruct inputs.
- Use empirical reconstruction quality (SSIM, PSNR, example images); do not claim formal differential privacy from Gaussian noise alone.
- Keep the reconstruction decoder as the primary attack. A label probe does not establish input privacy when the cloud already produces class predictions.
- Use all five max-pooling layers as split points. Pools 2 and 4 extend the original early, middle, and late comparison.
- Choose noise levels after a training-data accuracy/calibration pilot. Proposed relative levels 0, .05, .1, .2 are candidates, not fixed conclusions.
- The accuracy budget is at most 2 **percentage points** below the measured clean baseline. Lower reconstruction quality is an outcome to test, not a promised result.

## Week 1 completion checklist

- [x] Existing architecture/split unit tests pass locally.
- [ ] Every teammate can install the project and run tests.
- [x] Actual upstream weights load; record source and SHA256.
- [x] Full 10,000-image clean accuracy and environment are saved.
- [x] Clean split logits match unsplit logits across the evaluated batches (use documented numerical tolerance); record class agreement.
- [x] FP16 transmission accuracy and prediction changes are measured per split; cloud computation remains FP32.
- [x] Payload table is checked against real activations.
- [ ] Threat model, metrics, dataset separation, and Week 2 runtime placement are agreed.
- [x] Initial Introduction and Experimental Setup text plus related-work notes are drafted.
- [ ] A teammate reproduces the baseline; code, small results, and notes are reviewed for commit.

## Remaining five-week milestones

Use the [five-week group checklist](five_week_checklist.md) to track later weeks, owners, and completion criteria.

Week 2: working HTTP edge/cloud path, serialized byte accounting, timing, and
network profiles. Week 3: one verified reconstruction attack, noise pilot, then
additional splits as compute permits. Week 4: finish selected experiments and
freeze figures/results. Week 5: finish paper, dashboard, slides, and reproduction
review. Reserve writing time each week.
