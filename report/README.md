# SplitNet report

`report.pdf` is the compiled research report. `main.tex`, `references.bib`, `tables/`, and `figures/` are self-contained source.

## Compile independently

From this folder, use either:

```bash
tectonic main.tex
# Or a conventional TeX Live installation:
latexmk -pdf main.tex
```

Both produce `main.pdf`; copy/rename it to `report.pdf` for the final repository deliverable.

## Open in Overleaf

Download `dashboard/report-source.zip`, create an Overleaf project using **New Project → Upload Project**, and select that archive. The main document is `main.tex`. Choose pdfLaTeX or XeLaTeX. This archive contains the bibliography, generated tables, and all referenced figures; it needs no files outside the project.

The source is ready for Overleaf import. An upload to a team Overleaf account and team editing/sign-off are not claimed. Confirm the actual course page limit, required template/citation style, and deadline before submitting; the repository did not specify them.

Tables and figure assets are refreshed by `python misc/build_deliverables.py` from the repository root. If underlying results change, regenerate assets, recompile the PDFs, then rerun the builder to refresh the dashboard copies and source ZIPs.
