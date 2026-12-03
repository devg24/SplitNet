# Optional earlier presentation builder

The JavaScript builder requires the Artifact Tool Node runtime. The default repository build uses `python -m splitnet.tools.presentation.build_powerpoint`; see [the presentation guide](../../../slides/README.md).

Paths in these retained scripts have been updated for the new source layout. Run `build_powerpoint.mjs` with its required Node runtime; it reads `slides/source/content.json`, embeds `slides/source/figures/`, and writes only under `slides/.build/`. It does not replace the current final export automatically.
