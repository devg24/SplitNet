# SplitNet: Privacy-Preserving Edge–Cloud Split Inference

> COMS 6998 — Networks for AI · Final Project · Fall 2026

**Team:** SplitNet

| Name | UNI | GitHub |
| ---- | --- | ------ |
| Soaiba Nuzhat | sn3093 | TBD |
| Anoushka | ak5446 | TBD |
| Dev | dg3513 | TBD |

**One-line summary:** Evaluate how activation split depth, FP16 transmission, and Gaussian noise affect CIFAR-10 reconstruction leakage, classification accuracy, and transmission/latency costs. Findings pending.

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

## Final report (LaTeX + Overleaf)

- Write the report in **LaTeX using [Overleaf](https://www.overleaf.com/)**.
- The final report **must be included in this repo**, in `report/`:
  - the LaTeX source (`.tex`, `.bib`, figures, style files), and
  - the compiled `report.pdf`.
- To get it from Overleaf: _Menu → Download → Source_ and unzip into `report/`, or link the Overleaf project to GitHub (Overleaf premium / institutional access), or use _Menu → Git_ to pull it.
- Make sure `report/` compiles on its own from a clean checkout.

## Dashboard

The `dashboard/` folder is published as a static site with **GitHub Pages**. There is no required template: show your results however you like (plain HTML/JS, a notebook export, Plotly/Altair/D3 output, a static-site generator build, ...).

To turn it on, once, per repo: **Settings → Pages → Build and deployment → Source: GitHub Actions**. After that, every push to `main` redeploys. Check the **Actions** tab if something fails.

If your site needs a build step (e.g. `npm run build`), edit the marked section in `.github/workflows/pages.yml` and point the upload path at the build output.

## Submission checklist

- [ ] README filled in (team, summary, how to reproduce)
- [ ] Code in `src/` runs from a clean clone
- [ ] Final report source **and** PDF in `report/`
- [ ] Slides (PDF) in `slides/`
- [ ] Dashboard live on GitHub Pages and linked at the top of this README
- [ ] No secrets, API keys, or large raw datasets committed
- [ ] Every team member has commits in the repo

## Notes

- Commit early and often; use branches/PRs if it helps your team. Contribution history may be looked at.
- Don't commit credentials. Use environment variables and a `.env` file (already git-ignored).
- If you used AI tools, note how in `misc/` per the course policy.
