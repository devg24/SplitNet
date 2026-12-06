# Dashboard

`index.html`, `style.css`, `app.js` and `extensions.js` implement the interactive results dashboard. `data.json`, `extensions.json` and the files in `assets/` contain the saved evidence shown by the page. PDFs, PowerPoint and source ZIPs are checked-in downloads.

Preview from the repository root:

```bash
python -m http.server 8766 --directory dashboard
```

Open `http://127.0.0.1:8766/`. The dashboard is static and requires no build step. Update displayed data from the corresponding saved experiment results when those results change.

Edit the paper and slides in `report/` and `slides/`, then replace their copies here. The source ZIPs are self-contained LaTeX projects with `main.tex` at the archive root. `setup_guide.md` mirrors the teammate setup guide, with repository paths written for download readers. `build-manifest.json` records asset checksums.

The workflow in `.github/workflows/pages.yml` publishes this folder directly on pushes to main. A manual workflow may select another branch if the `github-pages` environment permits it. Local edits do not deploy the site.

[Published dashboard](https://networks-for-ai-coms6998-hw.github.io/project-SplitNet/)
