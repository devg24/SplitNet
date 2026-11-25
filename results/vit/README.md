# ViT extension results

DeiT-Tiny (`deit_tiny_patch16_224.fb_in1k`, frozen, ImageNet-pretrained) with a CIFAR-10
linear head, split after transformer block 6. The edge sends CLS plus 196, 147, 98 or 49
patch tokens as FP16 (75,648 / 56,832 / 38,016 / 19,200 bytes). Code: `src/splitnet/vit.py`.

| Folder | What it holds | Source |
| --- | --- | --- |
| `original_run/` | Head fitting, budget validation and the original 1,024-image accuracy (seed 606) | Anoushka's `splitnet_vit_results.zip`, as copied inside the 120-epoch privacy archive |
| `privacy_epochs_20/`, `_60/`, `_120/` | Reconstruction attack per budget (seed 707); 120 epochs is the main result, 20/60 are the attacker-length study | `misc/splitnet_vit_privacy_results*.zip` (decoder weights stay in the ZIPs) |
| `accuracy_full/` | All 10,000 TEST images, all four budgets plus the unsplit model, per-image logits and confidence | `python -m splitnet.vit_accuracy` (Tier 0.1) |

Known gaps:

- `original_run/requests.csv` (the 630 raw timing rows) is not in any committed archive. Those
  latencies used application-level sleeps, not a real network, and are superseded by the netem runs.
- The 49-token rung has no reconstruction decoder yet (needs the 120-epoch recipe on a GPU).
- The original latency numbers and the "adaptive" policy result should not be reported as
  measurements; see the plan doc.
