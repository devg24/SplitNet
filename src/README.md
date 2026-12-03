# Source code

Research code and operational tools live here, following the course template. The static website's browser assets remain in `dashboard/` so it can be published directly.

| Location | Contents |
| --- | --- |
| `splitnet/models/` | CIFAR VGG, split ViT, and the lightweight DeiT implementation |
| `splitnet/attacks/` | Reconstruction decoder, noise transmission, and image metrics |
| `splitnet/experiments/` | VGG baseline/pilot/sweep, ViT accuracy, robustness, offline policies, GPU profiling |
| `splitnet/networking/` | HTTP clients/servers, wire transport, policy controller, benchmark cases |
| `splitnet/networking/testbed/` | Docker configuration, packet shaping, trace generation, and network run scripts |
| `splitnet/analysis/` | Evidence joins, plots, compute accounting, and network summaries |
| `splitnet/tools/` | Weight download, publication builds, HTTP smoke check, and release validation |
| `notebooks/` | Standalone Colab workflows and their support scripts |
| `jobs/` | Slurm launch scripts |
| `archive/presentation/` | Optional earlier JavaScript presentation builder; not the default build route |

Install the package from the repository root with `python -m pip install -e .`. Run commands as modules, for example `python -m splitnet.experiments.vgg_baseline --help`. See [reproduction](../misc/guides/reproduction.md) for supported commands and [the move map](../misc/organization/path_map.csv) for previous names. `splitnet.data` remains the common dataset loader.
