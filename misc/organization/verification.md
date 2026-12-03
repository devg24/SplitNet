# Organization verification

The implementation starts from deliverables commit `0b7eb5d`. Existing measurements were relocated; training, classification sweeps, live policy experiments, and noise experiments were not rerun for this change.

## Evidence and paths

- Migration ledger: 571 original tracked entries; 478 changed locations, including many-to-one consolidation of nine identical Python source copies.
- All 393 protected evidence/archive/preregistration entries match their original SHA-256 hashes.
- All 200 local Markdown/HTML links checked before this verification note was added resolved; the organization validator reports the current count on each run.
- Both Colab notebooks parse, and their embedded standalone scripts match the local canonical support sources.
- Both Docker service bind mounts resolve to the repository root; `docker compose config --quiet` and shell syntax checks pass.
- All 40 package modules import successfully; 20 relocated module commands and four standalone/testbed commands respond to `--help`.

## Tests and builds

- Baseline before migration: 30 tests passed.
- Reorganized checkout: 33 tests passed, including three organization regression checks.
- A clean export of the staged files, excluding datasets, checkpoints, caches, and local presentation alternatives, also passed all 33 tests. Its imports were confirmed to resolve from the clean export rather than the working checkout.
- That clean export rebuilt extension figures, shared slide content, Beamer source, PowerPoint, dashboard data/copies, and source ZIPs; both organization and release validators passed.
- Both generated LaTeX ZIPs were extracted outside the repository and compiled independently with Tectonic.
- The paper remains 11 pages; the slide PDF and PowerPoint remain 23 slides. Their primary numerical findings were checked after regeneration; changed path/source-reference areas were visually inspected.
- Python package wheel built successfully. It contains the relocated modules and required testbed configuration/traces, without accidentally packaging notebook or archive namespaces.
- Synthetic HTTP smoke passed 22 raw/split/precision cases with full and partial batches. Its output is isolated under ignored `results/tmp/organization_http_smoke/`; the historical reproduction record was preserved.

## Limits

The clean-export check reused installed dependencies; it is not a new dependency installation on another teammate's computer. The presentation extra was added to the package configuration and installed locally for its supported builder. Document compilation downloaded missing TeX fonts. Neither a new GPU training run, a live Docker/network shaping experiment, nor a native Microsoft PowerPoint application test was performed. Deployment configuration was validated locally; no GitHub Actions run or publication was triggered.

Original preregistration and frozen metadata can intentionally contain historical paths. `path_map.csv` and `resolve_previous_path` in the organization validator provide exact file translations; changing those historical records would misrepresent the original run.
