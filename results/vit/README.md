# Vision Transformer results

The frozen DeiT-Tiny backbone has a fitted CIFAR-10 head and a split after block 6. Patch-token budgets are 196, 147, 98, and 49, with CLS preserved and FP16 transmission. [Implementation](../../src/splitnet/models/vit.py).

| Folder | Scope |
| --- | --- |
| `original_run/` | Original head fitting, selected settings, and 1,024-image pilot |
| `accuracy_full/` | Full 10,000-image TEST evaluation, all budgets |
| `accuracy_train_validation/` | Saved TRAIN-validation predictions used for offline policy fitting |
| `offline_policy/` | Matched-byte confidence policy comparison |
| `reconstruction/epochs_20/`, `epochs_60/`, `epochs_120/` | Original three-budget reconstruction duration study |
| `reconstruction/tokens_49/` | Later 49-token decoder and reproduction checks of saved decoders |

The 49-token reconstruction study has been completed. Re-identification is recorded separately in `results/comparison/reidentification/reid.csv`. The original pilot's application-delay timings are historical; packet-shaped network measurements are under `results/networking/`.

Original decoder/head artifacts remain in [the retained ZIPs](../../misc/artifacts/README.md). Extracted run metadata is immutable. Historical source scripts repeated in the result folders were byte-identical and have been consolidated into `src/notebooks/`; the original ZIP snapshots are retained.
