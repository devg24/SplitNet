# SplitNet: Privacy-Preserving Edge–Cloud Split Inference

> COMS 6998 — Networks for AI · Final Project · Fall 2026

**Team:** SplitNet

| Name | UNI |
| ---- | --- |
| Soaiba Nuzhat | sn3093 |
| Anoushka Khajanchi | ak5446 |
| Dev Goyal | dg3513 |

**Measured summary:** All 40 final TEST configurations meet the two-percentage-point accuracy budget. Pool 5 FP16 at alpha 0.50 scores 92.38% accuracy, 0.1453 reconstruction SSIM under the tested decoder, and 1,024 tensor bytes/image. The corrected TRAIN mean scores 0.1341 SSIM. These empirical results do not establish formal privacy or resistance to every attacker.

**Report:** [PDF](report/report.pdf) · [LaTeX source](report/main.tex) · [Bibliography](report/references.bib)

**Presentation:** [PDF](slides/final-presentation.pdf) · [Source](slides/main.tex) · [Rehearsal guide](slides/rehearsal.md)

**Dashboard:** `https://networks-for-ai-coms6998-hw.github.io/project-SplitNet/` (see [Dashboard](#dashboard))

**Group progress:** [Five-week checklist, suggested owners, and weekly deliverables](misc/five-week-checklist.md)

| Week | Main milestone |
| --- | --- |
| 1 | Verified baseline and agreed experimental setup (technical baseline complete; team review open) |
| 2 | HTTP edge/cloud system, byte accounting, and latency baselines |
| 3 | Reconstruction attacker and calibrated noise pilot |
| 4 | Complete experiments, figures, and Results draft; freeze results |
| 5 | Final paper, dashboard, slides, and reproduction review |

---

## Repository layout

This structure is a suggestion, not a straitjacket. Keep the top-level folders so we can find things, and organize the inside however fits your project.

```
.
├── src/         # All code: data collection, models, experiments, analysis
├── slides/      # Final presentation (PDF export + source if applicable)
├── report/      # Final report: LaTeX source + compiled PDF
├── misc/        # Anything else: proposal, figures, notes, meeting logs, data samples
├── dashboard/   # Static site published via GitHub Pages (free-form, no template)
└── .github/workflows/pages.yml   # Deploys dashboard/ to GitHub Pages
```

## Reproducing your work

**Teammates starting here:** follow the [setup and weights-download guide](misc/teammate-setup.md)
for cloning, downloading/extracting the exact checkpoint, verifying its checksum,
and reproducing the baseline. Model weights are not included in Git.

For a complete local setup, including networking, plotting, and checks, install
`python -m pip install -e '.[dev,network,figures]'`.
[Fresh-environment validation](results/week5/environment.json) and
[test output](results/week5/pytest.txt) record the tested versions; they do not replace independent teammate review.

The Week 1 baseline code lives in `src/splitnet/`. The upstream model is the
**28.15M-parameter CIFAR-10 VGG11-BN** from
[huyvnphan/PyTorch_CIFAR10](https://github.com/huyvnphan/PyTorch_CIFAR10).
Do not substitute an ImageNet checkpoint or the larger-model fork.

**1. Setup** (Python 3.10+):

```bash
python3 -m venv .venv
source .venv/bin/activate             # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q                 # Does not require data, GPU, or checkpoint
```

On the course GPU machine, retain a working CUDA-enabled PyTorch installation;
avoid overwriting it just to install the project.

**2. Data/checkpoint:** The evaluation script automatically downloads the CIFAR-10
test set to the git-ignored `data/` directory. Obtain the upstream `vgg11_bn.pt`
checkpoint from the source repository's linked [weights archive](https://drive.google.com/file/d/17fmN8eQdLpq2jIMQ_X0IXDPXfI9oVWgq/view),
extract it, and place the **single** file at `checkpoints/vgg11_bn.pt` (git-ignored).
The original repository reports 92.39% validation accuracy. Our full
10,000-image baseline measured **92.39%**; see
[Week 1 results](results/week1_summary.md) for split/FP16 measurements and provenance.

**3. Run:**

```bash
python -m splitnet.week1 --max-samples 256 --output results/tmp/smoke.json
python -m splitnet.week1                     # full 10,000-image test set
```

The script writes `results/week1_baseline.json` containing accuracy, checkpoint
SHA256, tensor dimensions, payload bytes, and split/FP16 logit differences.
Every evaluated batch is checked at each split; per-split FP32/FP16 accuracy
and prediction disagreements are recorded across the full requested dataset.
Week 2 measures HTTP request sizes and latency separately from these tensor sizes.

**4. Notes:** Assumptions are recorded in `misc/decisions.md` and the paper
structure is in `report/outline.md`. Tests are in `tests/`.
The Week 1 checklist is in [misc/week1-plan.md](misc/week1-plan.md), and initial
paper text is in [report/week1-draft.md](report/week1-draft.md).

### Week 2 HTTP benchmark

Install the networking dependencies and start the server from the repository root:

```bash
python -m pip install -e ".[network]"
python -m splitnet.server
```

In a second terminal with the same environment active, run `python -m splitnet.week2`.
It verifies raw upload and both transmission precisions at each of the five
max-pooling layers, then records bytes
and latency for unshaped HTTP and three emulated profiles. The default output
goes to `results/tmp/`. See the [measurement protocol](report/week2-methodology.md)
and [recorded results](results/week2_summary.md).

### Week 3 noise and reconstruction pilot

From the project root with the environment active and the checkpoint installed:

```bash
python -m splitnet.week3 --output results/tmp/week3_repro --decoder-dir checkpoints/week3_repro
```

The runner measures the utility pilot and trains clean and noise-aware decoders
at all five pooling layers. The [Week 3 results](results/week3/summary.md)
include selected levels, held-out reconstruction metrics and examples. The
[privacy methodology](report/week3-privacy-methodology.md) explains the data
partitions, calibration, decoder training and scoring.

### Week 5 control correction and evidence tables

The original Week 4 control used its TEST evaluation subset to construct a mean image.
The corrected control uses the saved Week 3 `decoder_train` TRAIN indices instead.
See [correction and evidence review](misc/week5-evidence-review.md) before reusing results.

```bash
# Control-only correction/recheck: CIFAR-10 required; classifier/decoder weights not needed.
python -m splitnet.correct_control --results-dir results/week4
# Rebuild combined table and audit from saved measurements; no weights/data needed.
python -m splitnet.evidence
# Refresh result plots and clean HTTP latency comparison.
python -m pip install -e '.[figures]'
python -m splitnet.figures
```

The correction command is idempotent for an already-corrected matching result folder.
For a new full TEST run, `python -m splitnet.week4` now constructs the control from
`results/week3/partitions.json`. This full run requires the classifier and frozen decoders.

### Dashboard and release checks

```bash
# Rebuild data, plots copied from saved results, source ZIPs, and dashboard PDF copies.
python misc/build_deliverables.py
python misc/validate_release.py
# Actual HTTP protocol smoke using a random model; no data/weights needed.
python misc/smoke_http.py
# Preview the static site (separate port from the inference server).
python -m http.server 8766 --directory dashboard
```

Open `http://127.0.0.1:8766/`. The dashboard follows three contributions: the 40-condition VGG explorer; ViT token budgets and 20/60/120-epoch reconstruction; and fixed/adaptive policies on STEP and LTE traces. Controls distinguish primary request misses from secondary time-weighted misses. It includes explicitly labeled sample sizes, live CPU versus T4-replay scope, negative matched-byte findings, CSVs, and the report, editable PowerPoint and slide PDF. VGG pilot images remain labeled separately from ViT TEST examples. Source CSVs remain authoritative. Rebuild after updating any report or slide PDF.

## Final report (LaTeX + Overleaf)

- Write the report in **LaTeX using [Overleaf](https://www.overleaf.com/)**.
- The final report **must be included in this repo**, in `report/`:
  - the LaTeX source (`.tex`, `.bib`, figures, style files), and
  - the compiled `report.pdf`.
- To get it from Overleaf: _Menu → Download → Source_ and unzip into `report/`, or link the Overleaf project to GitHub (Overleaf premium / institutional access), or use _Menu → Git_ to pull it.
- Make sure `report/` compiles on its own from a clean checkout.

## Dashboard

**Live dashboard:** [Open the SplitNet dashboard](https://networks-for-ai-coms6998-hw.github.io/project-SplitNet/)

The `dashboard/` folder is published as a static site with **GitHub Pages**. There is no required template: show your results however you like (plain HTML/JS, a notebook export, Plotly/Altair/D3 output, a static-site generator build, ...).

To turn it on, once, per repo: **Settings → Pages → Build and deployment → Source: GitHub Actions**. After that, every push to `main` redeploys. To publish the reviewed deliverables from a separate branch without merging main, a repository administrator must first allow that exact branch under **Settings → Environments → github-pages → Deployment branches and tags**, keeping the existing main rule. Then manually run **Deploy dashboard to GitHub Pages** in Actions and select `codex/three-contributions-deliverables` (or run `gh workflow run pages.yml --ref codex/three-contributions-deliverables`). This replaces the public dashboard with that branch’s `dashboard/` contents; it does not modify main. Check the **Actions** tab for deployment status. A later main-branch deployment replaces the site again.

If your site needs a build step (e.g. `npm run build`), edit the marked section in `.github/workflows/pages.yml` and point the upload path at the build output.

## Submission checklist

- [x] README filled in (team, measured summary, reproduction commands)
- [ ] Independent teammate reproduction from a clean clone (agent fresh-environment tests and synthetic HTTP smoke are recorded; pretrained/frozen-weight reproduction pending)
- [x] Self-contained final report source **and** compiled PDF in `report/` (group review and course-format confirmation pending)
- [x] Slides PDF and editable source in `slides/`; speaker plan/rehearsal checklist prepared
- [ ] Dashboard live on GitHub Pages and linked at the top of this README
- [x] Checked tracked files for raw datasets/model weights, large files, and recognizable credential patterns
- [x] Every team member has authored commits in local history (Week 5 delivery commit awaits push authorization)

## Notes

- Commit early and often; use branches/PRs if it helps your team. Contribution history may be looked at.
- Don't commit credentials. Use environment variables and a `.env` file (already git-ignored).
- If you used AI tools, note how in `misc/` per the course policy.

### ViT extension (branch `extension-artic`)

```bash
python -m pip install -e '.[dev,vit]'
python -m pytest -q
python -m splitnet.compute_cost        # edge vs cloud parameters and MACs -> results/compute/
python -m splitnet.vit_accuracy        # 10,000 TEST images, all token budgets -> results/vit/accuracy_full/
```

`vit_accuracy` downloads the DeiT-Tiny weights through timm on first use and refuses to run if
they differ from the original run's backbone fingerprint. On a MacBook it uses the MPS GPU
automatically. See [results/vit/README.md](results/vit/README.md).
