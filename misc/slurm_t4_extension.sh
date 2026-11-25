#!/bin/bash
#==============================================================================
# SplitNet extension: T4 runs that need no network shaping (branch extension-artic)
#   1. ViT accuracy on all 10,000 TEST images (should match the MacBook run exactly)
#   2. Cloud compute time per case on the T4, batch size 1
#
# One-time setup on the LOGIN node (small installs; torch itself is not touched):
#   python -c "import torch; print(torch.__version__)"      # e.g. 2.14.0 -> torchvision 0.29.*
#   pip install --user --no-deps "torchvision==0.29.*" "timm==1.0.22" pillow
#   (match torchvision to your torch: torch 2.N pairs with torchvision 0.(N+15))
# Copy from the MacBook (both are git-ignored):
#   checkpoints/deit_tiny_fb_in1k.pt   made on the Mac with: python -m splitnet.vit
#   checkpoints/vgg11_bn.pt            (already on the cluster from Week 4)
#
# Submit from the repo root:  sbatch misc/slurm_t4_extension.sh
#==============================================================================
#SBATCH --job-name=splitnet-t4-ext
#SBATCH --output=results/compute/slurm-%j.out
#SBATCH --error=results/compute/slurm-%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4

set -euo pipefail
mkdir -p results/compute
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}" HF_HUB_OFFLINE=1
if [ -d ".venv" ]; then source .venv/bin/activate; fi

echo "Host $(hostname)  $(date -Iseconds)"
python - <<'PY'
import importlib, sys, torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
missing = [m for m in ("torchvision", "timm", "PIL") if importlib.util.find_spec(m) is None]
if missing:
    sys.exit(f"Missing {missing}: see the setup lines at the top of this script")
PY
for f in checkpoints/deit_tiny_fb_in1k.pt checkpoints/vgg11_bn.pt data/cifar-10-batches-py/test_batch misc/splitnet_vit_privacy_results_epochs_120.zip; do
  [ -f "$f" ] || { echo "Missing $f"; exit 1; }
done

echo "=== 1. ViT accuracy, 10,000 TEST images, T4"
python -m splitnet.vit_accuracy --device cuda --batch-size 128 \
  --backbone-weights checkpoints/deit_tiny_fb_in1k.pt --output results/vit/accuracy_full_t4

echo "=== 2. Cloud compute per case, T4, batch size 1"
python -m splitnet.compute_profile --device cuda --models both \
  --backbone-weights checkpoints/deit_tiny_fb_in1k.pt \
  --vit-head results/vit/accuracy_full_t4/cifar10_head.pt \
  --output results/compute/t4_cloud_compute.csv

echo "Done. Copy back: results/vit/accuracy_full_t4/ and results/compute/t4_cloud_compute.*"
