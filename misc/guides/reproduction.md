# Reproduction guide

Run these commands from the repository root after the [setup guide](setup.md). Preserve the recorded evidence by writing new experiment runs to `results/tmp/` or a new run directory. Do not overwrite a published run while checking the organization.

## Tests and protocol checks

```bash
python -m pytest -q
python -m splitnet.tools.validate_organization
python -m splitnet.tools.smoke_http --output results/tmp/http_smoke
```

The HTTP check uses a synthetic random model and checks protocol/logit correctness. It is not a pretrained accuracy result.

## VGG

```bash
python -m splitnet.experiments.vgg_baseline --max-samples 256 --output results/tmp/vgg_baseline.json
python -m splitnet.networking.legacy_server
# In a second terminal:
python -m splitnet.experiments.legacy_http
python -m splitnet.experiments.vgg_pilot --output results/tmp/vgg_pilot --decoder-dir checkpoints/vgg_pilot_repro
python -m splitnet.experiments.vgg_sweep --output results/tmp/vgg_sweep
```

The pilot and full sweep require the documented classifier and decoder inputs. Original checkpoints stay in the ignored `checkpoints/` directory. The full sweep uses the saved pilot partitions by default.

## ViT and robustness

```bash
python -m splitnet.experiments.vit_accuracy --help
python -m splitnet.experiments.vit_offline_policy --help
python -m splitnet.experiments.robustness --help
python -m splitnet.experiments.vit_robustness --help
```

[ViT results](../../results/vit/README.md) identify the original head and backbone fingerprint. Robustness commands describe the training recipe; executing them can require the original weights and substantial compute. Their defaults write to the corresponding experiment directories, so inspect arguments before a new run. The 49-token runner expects the original 120-epoch archive extracted under `results/vit/reconstruction/tokens_49/src/` (ignored by Git).

Standalone GPU notebooks: [token/network extension](../../src/notebooks/vit_adaptive.ipynb) and [reconstruction](../../src/notebooks/vit_reconstruction.ipynb). They embed the support scripts for Colab and retain the external archive member names expected by the original experiment.

## Packet-shaped networking

See [the testbed](../../src/splitnet/networking/testbed/README.md). Host commands use the repository root:

```bash
REQUESTS=10 sh src/splitnet/networking/testbed/run_static.sh unshaped
THRESHOLD=0.835 CLOUD=t4 sh src/splitnet/networking/testbed/run_policies.sh
```

These require Docker, the model inputs, and (for T4 replay) saved logits and the measured compute profile. They start containers and produce new timings. They are not required for a source-only release check. The [preregistration](../methodology/network_preregistration.md) is preserved as an immutable historical record; use the current testbed guide for runnable paths.

## Saved-result analysis and deliverables

```bash
python -m splitnet.analysis.compute_cost --help
python -m splitnet.analysis.evidence --help
python -m splitnet.analysis.figures --help
python -m splitnet.analysis.static_t4 --help
python -m splitnet.analysis.policy_summary --help
python -m splitnet.tools.build_figures
python -m splitnet.tools.presentation.content
python -m splitnet.tools.presentation.build_beamer
python -m splitnet.tools.presentation.build_powerpoint
```

Compile the [paper](../../report/README.md) and [slide PDF](../../slides/README.md), then run:

```bash
python -m splitnet.tools.build_deliverables
python -m splitnet.tools.validate_release
```

Publication builders read existing experimental evidence. They do not train attackers. The PowerPoint builder needs the `presentation` extra; plot builders need `figures`. Tectonic or a TeX installation is required to compile PDFs. These external tools are separate from inference dependencies.
