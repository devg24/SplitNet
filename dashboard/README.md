# Dashboard

`index.html`, `style.css`, `app.js`, and `extensions.js` are the website source. Data JSON, copied result figures/CSVs, PDFs, PowerPoint, and ZIPs are publication outputs generated from the repository evidence and final deliverables.

From the repository root:

```bash
python -m splitnet.tools.build_deliverables
python -m splitnet.tools.validate_release
python -m http.server 8766 --directory dashboard
```

Open `http://127.0.0.1:8766/`. Edit primary PDFs in `report/` and `slides/`, not their dashboard copies. The source ZIPs contain self-contained LaTeX projects with `main.tex` at the archive root.

The existing workflow is `.github/workflows/pages.yml`. Pushes to main trigger deployment; a manual workflow can select another branch only if the `github-pages` environment permits it. A repository administrator manages that allowlist. This organization branch does not automatically deploy, merge, or alter deployment permissions.

The published site can therefore differ from the checked-in version. Public URL: https://networks-for-ai-coms6998-hw.github.io/project-SplitNet/.
