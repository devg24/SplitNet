# SplitNet report

[report.pdf](report.pdf) is the team's selected final submission PDF, copied exactly from `SplitNet preview (2).pdf` on December 7, 2026. The dashboard serves an identical copy.

## Editable source

`main.tex` is the sole LaTeX source file for the paper. It contains the final report's text, all 11 tables, all 9 references, and the ViT/networking sections. The former extension files, table fragments and separate bibliography have been consolidated and removed. Only the images in `figures/` remain external.

The source was reconstructed from the selected PDF and verified to compile to 11 pages. It preserves the paper's content, section structure, tables and figure panels; line wrapping and float placement may differ from the supplied PDF. The selected submission PDF is retained unchanged.

## Compile

From this folder, run:

```bash
tectonic main.tex
# Or:
latexmk -pdf main.tex
```

This produces `main.pdf` for preview. Do not replace the selected `report.pdf` unless the team approves the newly compiled version for submission.

For Overleaf, import `dashboard/report-source.zip`, select `main.tex` and use pdfLaTeX or XeLaTeX. No separate bibliography run or included LaTeX files are required. Saved measurements are indexed in [results/](../results/README.md).
