# Presentation

- [presentation.pptx](presentation.pptx): editable class deck with speaker notes.
- [presentation.pdf](presentation.pdf): PDF version with the same slide order and findings.
- [rehearsal.md](rehearsal.md): speaking guide and audience questions.
- `source/main.tex` and `source/figures/`: self-contained Beamer source.

There are 23 slides: 20 main slides and three appendix slides.

Edit the PowerPoint directly in PowerPoint or Keynote. Edit `source/main.tex` for the Beamer version. To compile its PDF, run from `slides/source/`:

```bash
tectonic main.tex
# Or:
latexmk -pdf main.tex
```

Copy `main.pdf` to `slides/presentation.pdf`. Keep both versions consistent when changing slide content. No custom presentation-generation code is included.

After a revision, update the copies in `dashboard/presentation.pptx`, `dashboard/presentation.pdf` and `dashboard/presentation-source.zip`. The source ZIP contains the contents of `source/`, with `main.tex` at its root.
