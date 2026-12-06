# Retained experiment archives

These are original input artifacts, not the normal place to edit code or run an experiment. ZIP members and archive bytes are unchanged so saved checksums and extraction instructions remain meaningful.

| Archive | Contents |
| --- | --- |
| `vit_privacy_epochs_20.zip` | Original 20-epoch ViT privacy run and decoder/head weights |
| `vit_privacy_epochs_60.zip` | Original 60-epoch run and decoder/head weights |
| `vit_privacy_epochs_120.zip` | Original 120-epoch run, decoders, head, and original-run metadata |

Large external VGG/backbone checkpoints are excluded from Git. These smaller retained archives include weights; the two cases should not be confused. Extracted CSVs and metadata are under `results/vit/`. Identical standalone Python source copies have been consolidated in `src/notebooks/`; archive members remain untouched.
