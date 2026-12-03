# Teammate setup and final reproduction

These instructions describe the reorganized checkout. An older main-branch checkout uses the previous paths; consult the migration map when switching versions.

You need a local copy of the weights only if you will run model inference on that machine. Tests and paper/results review work without weights. A shared GPU machine needs one shared copy.

## 1. Get the code and environment

For a first checkout:

```bash
git clone https://github.com/networks-for-ai-coms6998-hw/project-SplitNet.git
cd project-SplitNet
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
```

On Windows PowerShell, use `py -m venv .venv` and `.venv\Scripts\Activate.ps1` instead of the two environment creation/activation commands above. The remaining Python commands are the same. On an existing checkout, use `git pull --ff-only` from the project root to get updates; finish or save any local changes first. The current suite includes **13 tests**; see the recorded test output (checkout file: `results/reproduction/pytest.txt`). No GPU, data, or weights are needed for these tests.

## 2. Download the pretrained weights

1. Open the author's [Google Drive weights archive](https://drive.google.com/file/d/17fmN8eQdLpq2jIMQ_X0IXDPXfI9oVWgq/view), also linked by the [original model repository](https://github.com/huyvnphan/PyTorch_CIFAR10).
2. Download `state_dicts.zip` (about 933 MB). Google Drive may show a large-file scan notice; this is the same author-linked archive used for our baseline.
3. Open/unzip the archive. Inside `state_dicts/`, find **`vgg11_bn.pt`**. The archive includes other models; use this exact file.
4. Create a folder named `checkpoints` directly inside your `project-SplitNet` checkout, then copy `vgg11_bn.pt` into it. The final layout must be:

```text
project-SplitNet/
├── checkpoints/
│   └── vgg11_bn.pt
├── src/
├── tests/
└── pyproject.toml
```

Alternatively, copy Anoushka's already-downloaded `checkpoints/vgg11_bn.pt` into the same location on your machine. You do not need the whole archive if a teammate shares that single file. Avoid substituting an ImageNet checkpoint or another VGG variant. The weights and datasets are excluded from Git, so cloning the repository does not download them.

## 3. Verify that the file matches our baseline

With the environment active, run this from the project root:

```bash
python -c "from pathlib import Path; from splitnet.experiments.vgg_baseline import checksum; actual = checksum(Path('checkpoints/vgg11_bn.pt')); print(actual); assert actual == 'b92b952ecd5337b132bbdd668e25974308e7733e9b4cb2fa8677591d21d5c0d1', 'Checkpoint does not match the recorded baseline'"
```

The printed SHA256 must be:

```text
b92b952ecd5337b132bbdd668e25974308e7733e9b4cb2fa8677591d21d5c0d1
```

If it differs, check the filename and source before using it for experiments. A “Missing checkpoints/vgg11_bn.pt” error usually means the file is in the wrong folder or the command was run outside the project root.

## 4. Run a smoke test, then reproduce the baseline

```bash
python -m splitnet.experiments.vgg_baseline --max-samples 256 --output results/tmp/my_smoke.json
python -m splitnet.experiments.vgg_baseline --output results/tmp/my_baseline.json
```

The first run automatically downloads CIFAR-10 into `data/`. CPU is sufficient for Week 1. `results/tmp/` is ignored by Git so your verification runs do not replace the team's recorded baseline.

Our recorded full-test accuracy is **92.39% (9,239/10,000)**. Clean split inference matched the full model at all five pools. FP16 changed one prediction at Pool 2 and left predictions identical at the other four pools. The smoke subset accuracy was 92.58%. Use all 10,000 images when comparing the full baseline. Small logit differences across hardware and software are possible. See the full-test results (checkout file: `results/vgg/baseline/README.md`) for per-pool accuracy and byte counts.

## If CIFAR-10 downloads very slowly

The original host was slow during our run. You may stop that download with Ctrl+C and use the same MIT course mirror we used. The following command downloads the archive, verifies TorchVision's original checksum, and extracts it into `data/`:

```bash
python -c "from torchvision.datasets.utils import download_and_extract_archive; download_and_extract_archive('https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python/resolve/main/cifar-10-python.tar.gz', 'data', filename='cifar-10-python.tar.gz', md5='c58f30108f718f92721af3b95e74349a')"
```

Then rerun the evaluation commands. Keep the checksum check enabled. Download locations and checksums are recorded in week1_provenance.json (checkout file: `results/vgg/baseline/provenance.json`).

## What to send back to the team

Record whether tests passed, your full-test accuracy, checkpoint SHA256, device, and any installation issues. Review the measured results (checkout file: `results/vgg/baseline/README.md`) and Week 1 checklist (checkout file: `misc/archive/weekly_plans/week1_plan.md`). Coordinate the shared GPU schedule and Week 2 deployment placement together.

## Final delivery workflow

For networking, figures, and tests, install `python -m pip install -e '.[dev,network,figures]'`.
The exact locally tested versions are in requirements-tested.txt (checkout file: `misc/guides/requirements_tested.txt`).
The GPU evaluation intentionally ran without torchvision; retain the shared CUDA PyTorch and use
`python -m pip install --no-deps -e .` only after verifying the needed NumPy/dependencies are already installed.
Do not replace the shared CUDA environment with the laptop package versions.

Weight-free checks:

```bash
python -m pytest -q
python -m splitnet.tools.smoke_http
python -m splitnet.analysis.evidence
python -m splitnet.tools.build_deliverables
python -m splitnet.tools.validate_release
```

The smoke uses a seeded random classifier and actual localhost HTTP, checking raw RGB and all
five pools/both precisions on batches of three and one. It verifies protocol behavior, not pretrained utility.

With data but no model weights, `python -m splitnet.analysis.correct_control --results-dir results/vgg/main`
rechecks the fixed TRAIN control without changing matching corrected files.

For pretrained smoke evaluation use the Week 1 commands above. For final reconstruction you also need all ten
original `checkpoints/week3/pool*_clean.pt` and `pool*_noise_aware.pt` files from Anoushka, or retrain using the saved
Week 3 configuration into a different output folder. Retrained weights must not be represented as the exact original
frozen decoder run. Use `python -m splitnet.experiments.vgg_sweep --output results/tmp/week4_check --max-samples 256 --recon-count 64`
for a small frozen-weight check. Full defaults evaluate all 10,000 TEST images and 512 reconstructions.

To verify the report independently, copy `report/` to a clean directory and compile `main.tex` with Tectonic or latexmk.
Use `report/README.md` for the Overleaf import. Slides have their own self-contained source and rehearsal guide.

## Independent review record (teammate to complete)

The agent has run fresh-environment validation; an independent teammate has not yet signed off.
Record your name/date, environment, test outcome, pretrained smoke/baseline accuracy, checkpoint hash,
which decoder files you used, installation issues, and any numerical differences in a new reviewed result file.
Do not check off independent reproduction based only on the agent's recorded run.
