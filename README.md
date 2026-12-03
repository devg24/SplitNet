# SplitNet

**COMS 6998 — Networks for AI · Fall 2026**

SplitNet studies what a device should send to a cloud image classifier. We evaluate how representation depth, token count, and network adaptation affect classification, reconstruction, image identification, communication, and latency on CIFAR-10.

| Team member | UNI |
| --- | --- |
| Soaiba Nuzhat | sn3093 |
| Anoushka Khajanchi | ak5446 |
| Dev Goyal | dg3513 |

## Start here

- **Read the findings:** [report PDF](report/report.pdf) and [report source](report/README.md).
- **Present the project:** [PowerPoint](slides/presentation.pptx), [slide PDF](slides/presentation.pdf), and [speaking guide](slides/rehearsal.md).
- **Explore the results:** [dashboard](dashboard/README.md) and [experiment index](results/README.md).
- **Run the code:** [setup](misc/guides/setup.md) and [reproduction commands](misc/guides/reproduction.md).
- **Find a moved file or command:** [organization guide](misc/organization/README.md) and [complete path map](misc/organization/path_map.csv).

## The three studies

1. **VGG representations:** five pooling boundaries, reduced transmission precision, and activation noise; follow-up experiments examine attacker duration, class-mean controls, and image re-identification.
2. **ViT token budgets:** merge patch tokens at a fixed block-6 boundary, measure classification and reconstruction, and compare image fidelity with identification among 512 candidates.
3. **Adaptive networking:** compare fixed budgets, bandwidth selection, and confidence-triggered retries on packet-shaped links, separating live CPU inference from T4 compute estimates and replay.

The report states the findings and their limits. Reconstruction quality is not a formal privacy guarantee; gallery identification, device slowdown estimates, and replay results apply to their specified experimental settings.

## Repository layout

| Folder | Purpose |
| --- | --- |
| [src/](src/README.md) | Models, attacks, experiments, analysis, build tools, network testbed, jobs, and notebooks |
| [results/](results/README.md) | Saved numerical evidence, experiment metadata, and frozen run records |
| [report/](report/README.md) | Independently compilable LaTeX paper and compiled `report.pdf` |
| [slides/](slides/README.md) | Current presentation exports and their shared source |
| [dashboard/](dashboard/README.md) | Static website and generated publication copies |
| [misc/](misc/README.md) | Setup guides, methodology, course records, retained artifacts, and historical documents |
| tests/ | Tests of split correctness, token merging, policies, evidence joins, and repository organization |

The five course-template folders (`src`, `report`, `slides`, `dashboard`, `misc`) are retained. Dependencies are defined in [pyproject.toml](pyproject.toml). Downloaded datasets, large checkpoints, and temporary runs are ignored by Git.

## Quick start

Python 3.10 or newer, from a clean checkout:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,network,figures,vit,presentation]'
python -m pytest -q
```

Tests do not download data or model weights. For inference, follow the [checkpoint guide](misc/guides/setup.md). For commands that only read saved evidence, see [reproduction](misc/guides/reproduction.md).

To rebuild publication assets without training models:

```bash
python -m splitnet.tools.build_figures
python -m splitnet.tools.presentation.content
python -m splitnet.tools.presentation.build_beamer
python -m splitnet.tools.presentation.build_powerpoint
# Compile the paper and Beamer PDF as described in report/ and slides/.
python -m splitnet.tools.build_deliverables
python -m splitnet.tools.validate_release
```

## Dashboard

[GitHub Pages dashboard](https://networks-for-ai-coms6998-hw.github.io/project-SplitNet/)

The checked-in website can be newer than the published site. Preview locally with:

```bash
python -m http.server 8766 --directory dashboard
```

[Deployment instructions](dashboard/README.md) describe the existing GitHub Pages workflow. Reorganizing this branch does not deploy it.

## Project records

[Decisions](misc/decisions.md) · [contributions](misc/contributions.md) · [AI assistance](misc/ai_assistance.md) · [historical weekly plans](misc/archive/weekly_plans/five_week_checklist.md)

Keep these records accurate. Historical run metadata and the network preregistration retain their original bytes; the path map resolves their previous repository locations.
