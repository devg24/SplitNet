# SplitNet presentation

The deck asks "what should the edge send?" and tests three shortcuts that follow the paper's contributions: VGG split depth and noise, ViT token budgets with attacker duration and re-identification, and adaptive transmission on packet-shaped links.

- `final-presentation.pptx`: editable PowerPoint, with native text/tables, embedded result figures, and speaker notes with evidence and limitations.
- `final-presentation.pdf`: matching-content Beamer PDF, 20 main slides and three appendix slides. Typography/layout differ from the PowerPoint; numerical claims and order are shared.
- `content.json`: shared presentation content and speaker notes, written by `misc/slide_content.py`.
- `main.tex`: generated Beamer source; figures are self-contained in `figures/`.
- `rehearsal.md`: suggested speaking structure and questions; no completed human rehearsal is claimed.

From the repository root, regenerate scientific assets with `python misc/build_extension_assets.py` (Matplotlib required), then `python misc/slide_content.py` and `python misc/build_slides.py`. Compile `slides/main.tex` from `slides/` with `latexmk -pdf main.tex` (or `tectonic main.tex`), and copy `main.pdf` to `final-presentation.pdf`.

Build the PowerPoint with `python slides/build_powerpoint.py` (requires `python-pptx`). It reproduces the layout of the original `build_powerpoint.mjs`/`author_powerpoint.mjs` authoring scripts, which need the `@oai/artifact-tool` runtime and are kept for reference. The December 2 build was checked for text fit with Arial metrics and for package integrity with python-pptx; no office application test is claimed.

Use the appendix for sample-size distinctions and secondary time-weighted metrics. Rehearse against the actual allotted duration. Do not describe T4 replay as a live remote-GPU deployment. Policy privacy is bounded by the single-payload results (every rung is identifiable; escalated images count at least at 196 tokens), not measured directly.
