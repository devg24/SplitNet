# SplitNet presentation

The revised deck follows the paper's three contributions: VGG representation experiments, ViT reconstruction and training duration, and adaptive transmission on packet-shaped links.

- `final-presentation.pptx`: editable PowerPoint, with native text/tables, embedded result figures, and speaker notes with evidence and limitations.
- `final-presentation.pdf`: matching-content Beamer PDF, 18 main slides and three appendix slides. Typography/layout differ from the PowerPoint; numerical claims and order are shared.
- `content.json`: shared presentation content and source notes.
- `main.tex`: generated Beamer source; figures are self-contained in `figures/`.
- `rehearsal.md`: suggested speaking structure and questions; no completed human rehearsal is claimed.

From the repository root, regenerate scientific assets with `python misc/build_extension_assets.py` (Matplotlib required), then `python misc/build_slides.py`. Compile `slides/main.tex` from `slides/` with `tectonic main.tex`, and copy `main.pdf` to `final-presentation.pdf`.

The PowerPoint authoring source is `build_powerpoint.mjs` and `author_powerpoint.mjs`. It requires the first-party `@oai/artifact-tool` authoring runtime; it is not an inference dependency. It writes a draft and previews under `.build/`. The delivered PPTX was separately checked for package integrity, geometry, native tables, importability, embedded figures, and rendered appearance. No native Microsoft PowerPoint application test is claimed.

Use the appendix for sample-size distinctions and secondary time-weighted metrics. Rehearse against the actual allotted duration. Do not describe T4 replay as a live remote-GPU deployment or infer policy privacy from the single-payload reconstruction study.
