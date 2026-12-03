# Presentation

- [presentation.pptx](presentation.pptx): current editable class deck.
- [presentation.pdf](presentation.pdf): current PDF, with the same slide order and findings.
- [rehearsal.md](rehearsal.md): proposed speaking guide and questions.
- `source/content.json`: shared text, tables, image references, citations, and notes.
- `source/main.tex`, `source/figures/`: self-contained Beamer PDF source.

There are 23 slides: 20 main slides and three appendix slides. The current team deck is distinct from older local audience-reviewed alternatives, preserved under `misc/archive/presentations/` when present.

## Supported build route

From the repository root, after installing `.[figures,presentation]`:

```bash
python -m splitnet.tools.build_figures
python -m splitnet.tools.presentation.content
python -m splitnet.tools.presentation.build_beamer
python -m splitnet.tools.presentation.build_powerpoint
```

The content generator is `src/splitnet/tools/presentation/content.py`. Edit it when changing shared slide wording; it writes `source/content.json`. The Python PowerPoint builder is the supported default. The earlier JavaScript builder is retained under `src/archive/presentation/` as an optional historical route requiring the Artifact Tool runtime.

Compile the PDF from `slides/source/` using `tectonic main.tex` (or `latexmk -pdf main.tex`), then copy its `main.pdf` to `slides/presentation.pdf`. The Beamer and PowerPoint layouts differ; their numerical content and order are shared. No native PowerPoint application test is implied by a successful build.

After either final export changes, run `python -m splitnet.tools.build_deliverables` and `python -m splitnet.tools.validate_release` to update the dashboard copies and source ZIP.
