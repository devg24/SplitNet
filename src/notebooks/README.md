# Standalone notebooks

- [vit_adaptive.ipynb](vit_adaptive.ipynb): original GPU token-budget and network extension.
- [vit_reconstruction.ipynb](vit_reconstruction.ipynb): supervised reconstruction experiment.

The Python files beside the notebooks are their standalone support sources. Colab notebooks embed these sources so they run without cloning this repository. They use the original external archive filenames and members; those names are not repository paths and have been retained. The modern local package, full TEST evaluation, and robustness commands are indexed in [the reproduction guide](../../misc/guides/reproduction.md).

These notebooks document the original workflows. Later 49-token, re-identification, and VGG robustness results are under `results/` and use the local experiment modules.
