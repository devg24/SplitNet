# <Project Title>

> COMS 6998 — Networks for AI · Final Project · <Semester>

**Team:** <Group name>

| Name | UNI | GitHub |
| ---- | --- | ------ |
|      |     |        |
|      |     |        |
|      |     |        |

**One-line summary:** <What did you build / study, and what did you find?>

**Dashboard:** `https://networks-for-ai-coms6998-hw.github.io/project-<group-name>/` (see [Dashboard](#dashboard))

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

Fill this in. A reader should be able to go from a fresh clone to your main results.

1. **Setup:** <Python version, `pip install -r requirements.txt`, etc.>
2. **Data:** <where it comes from, how to download it, or where it lives in the repo. Don't commit large files.>
3. **Run:** <the commands that produce your main results/figures>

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
