# SplitNet report

[report.pdf](report.pdf) is the compiled paper. `main.tex`, `extension_methodology.tex`, `extension_results.tex`, `references.bib`, `tables/` and `figures/` form a self-contained LaTeX project.

## Edit and compile

Edit the LaTeX source directly. From this folder, compile with either:

```bash
tectonic main.tex
# Or:
latexmk -pdf main.tex
```

Copy the resulting `main.pdf` to `report.pdf`. Tables and figures are checked in; no Python document generator is required. Saved measurements are indexed in [results/](../results/README.md).

For Overleaf, upload `dashboard/report-source.zip` as a new project and select `main.tex`. Use pdfLaTeX or XeLaTeX.

After a revision, update `dashboard/report.pdf` and `dashboard/report-source.zip` to match this folder. The dashboard serves these checked-in files directly.
