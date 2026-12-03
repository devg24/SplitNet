# Week 5 validation and remaining human checks

Date: November 23, 2026. This is an **agent-run validation**, not independent teammate sign-off.

## Executed successfully

- Created a fresh Python virtual environment and installed `.[dev,network,figures]` from the local repository. Exact environment and package versions are saved in `environment.json` and `misc/guides/requirements_tested.txt`.
- Ran the current suite: **13 passed**. Full output is in `pytest.txt`.
- Ran **22 actual localhost HTTP smoke cases** using a seeded random model: raw RGB and all five splits/both precisions, batches of three and one, comparing returned logits with precision-matched local references. All passed. `http_smoke.json` explicitly labels these synthetic checks; they are not pretrained utility results.
- Built static dashboard data and assets from saved results. Validated all 40 displayed accuracy/reconstruction conditions against CSVs, corrected control values, local asset references, PDF copies, and source ZIP integrity.
- Compiled the six-page report and 13-slide Beamer deck with Tectonic 0.17.0, then extracted each source ZIP into a clean temporary directory and compiled it independently. Both resolve their included source assets and bibliography without model weights. PDF pages were rendered and inspected. No overfull boxes or undefined references remained in the final compile logs; benign underfull paragraph warnings occur in the report.
- Browser-tested configuration selection, clean/noisy timing captions, table filtering/sorting, and the existing narrow/mobile and 1280px desktop layouts. The site has no backend or runtime CDN dependencies.

## Still requires original weights or people

- Original classifier and ten frozen decoder files are absent locally. Pretrained smoke/full experimental reproduction and final TEST decoder example grids are therefore not claimed.
- Existing reconstruction images on the dashboard are explicitly labeled Week 3 TRAIN holdout.
- One final evaluation seed is documented; independent repeats are not claimed.
- The group must confirm actual deadline, page/template/citation requirements, presentation duration, assigned speakers, rehearsal timing, team Overleaf editing, and final editorial approval.
- A teammate who did not write the instructions must reproduce the workflow and record their own result. This agent's fresh-environment run does not satisfy that independent requirement.

Publication status is recorded separately after deployment; preparing a site is not proof that the updated version is live.
