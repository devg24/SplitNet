# Repository organization

The course folders remain `src/`, `report/`, `slides/`, `dashboard/`, and `misc/`. Code is grouped by responsibility under `src/splitnet/`; readers enter through the root README, reproduction guide, and results index. This branch implements the reorganization; no experiment is rerun by moving its evidence.

## Navigation

- [Source map](../../src/README.md)
- [Reproduction commands](../guides/reproduction.md)
- [Results index](../../results/README.md)
- [Current paper](../../report/README.md) and [presentation](../../slides/README.md)
- [Complete old-to-new path map](path_map.csv)

## Naming and ownership

Use lowercase `snake_case` for new project files and directories. Keep conventional names such as `README.md`, `Dockerfile`, and `main.tex`. The final artifacts are `report/report.pdf`, `slides/presentation.pdf`, and `slides/presentation.pptx`. The PDF and PowerPoint share a basename.

Existing public download URLs, saved run names, condition identifiers, external ZIP member names, and original metadata are exceptions: changing them would change the meaning or provenance of an experiment. Original CSV/JSON/log/array evidence is byte-preserved. Network preregistration is immutable. Historical records may name old paths; the path map is the translation, not a rewritten account of what originally ran.

Each figure/CSV originates in saved results or a documented builder. Report and slide projects keep their own figure copies so they compile independently. The dashboard is a publication destination: edit primary report/slides and regenerate its copies. Do not hand-edit the copied PDFs, CSVs, or ZIPs.

## What moved

- Week-named VGG results now live under `results/vgg/{baseline,pilot,main}/`.
- Network results distinguish `legacy_http`, `static/{cpu,t4_estimate}`, and `adaptive/{cpu,t4_replay}`.
- Robustness evidence lives with the corresponding VGG, ViT, networking, or cross-model comparison.
- Executable tools, notebook workflows, and Slurm jobs moved into `src/`.
- Model definitions, attacks, networking, experiment runners, and analysis have separate package folders.
- Historical plans, report drafts, and handoffs moved into `misc/archive/`.
- Retained ZIP inputs are in `misc/artifacts/`; active standalone notebook helper code is in `src/notebooks/`.
- Nine byte-identical Python source copies from result bundles were consolidated into the three existing notebook support scripts. Original archives remain untouched.
- Local untracked audience-reviewed presentation alternatives were preserved under `misc/archive/presentations/audience_review/`; they are not the current team deck and are not automatically committed.

## Commands and infrastructure

Use `python -m splitnet.<group>.<module>` after installing the package. For example, `splitnet.week1` is now `splitnet.experiments.vgg_baseline`; `splitnet.netbench` is now `splitnet.networking.benchmark`. The complete filename map also identifies renamed modules. All internal imports and current commands have been updated; old launch commands are not compatibility aliases.

The network testbed moved to `src/splitnet/networking/testbed/`. Its Compose mount traverses back to the repository root, and launch scripts use the new paths inside `/repo`. Testbed guides use repository-root commands. Optional JavaScript slide builders are under `src/archive/presentation/`; the supported Python builder is `splitnet.tools.presentation.build_powerpoint`.

The GitHub Pages workflow uses `PYTHONPATH` for standard-library-only publication builds. It retains its existing branch triggers, environment protections, and deployment destination. Nothing is published merely by reorganizing this local branch.

## Verification

```bash
python -m pytest -q
python -m splitnet.tools.validate_organization
python -m splitnet.tools.validate_release
```

The organization validator checks that moved files exist, immutable evidence and input archives retain their recorded hashes, local Markdown/HTML links resolve, internal modules are discoverable, and the Docker bind mount reaches the checkout root. The release validator checks generated dashboard data and download copies. The tests and synthetic HTTP smoke check cover algorithm/protocol correctness without claiming new scientific measurements.

The path map is a migration ledger. It retains original path spellings and hashes intentionally; its entries should not be passed through a later search-and-replace operation.

Detailed checks and their scope are recorded in [verification.md](verification.md).
