#!/bin/bash
#==============================================================================
# SplitNet extension: cloud compute time per case on the T4 (branch extension-artic)
#
# Needs only torch + numpy from the course's shared environment. No pip installs:
# without timm, the ViT uses splitnet.models.deit_lite (identical outputs to timm, checked
# in tests) and plain-PyTorch preprocessing (timing only, never accuracy).
#
# Before submitting, copy from the MacBook (both git-ignored):
#   checkpoints/deit_tiny_fb_in1k.pt   made on the Mac with: python -m splitnet.models.vit
#   checkpoints/vgg11_bn.pt            (already on the cluster from full TEST evaluation)
# Submit from the repo root:  sbatch src/jobs/profile_t4.sh
#==============================================================================
#SBATCH --job-name=splitnet-t4-compute
#SBATCH --output=results/compute/slurm-%j.out
#SBATCH --error=results/compute/slurm-%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4

set -euo pipefail
mkdir -p results/compute
source /home/coms6998-shared/env.sh
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

echo "Host $(hostname)  $(date -Iseconds)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
for f in checkpoints/deit_tiny_fb_in1k.pt checkpoints/vgg11_bn.pt data/cifar-10-batches-py/test_batch \
         misc/artifacts/vit_privacy_epochs_120.zip results/vit/original_run/run.json; do
  [ -f "$f" ] || { echo "Missing $f"; exit 1; }
done

python -m splitnet.experiments.compute_profile --device cuda --models both \
  --backbone-weights checkpoints/deit_tiny_fb_in1k.pt \
  --vit-head results/compute/cifar10_head.pt \
  --output results/compute/t4_cloud_compute.csv

echo "Done. Copy back results/compute/t4_cloud_compute.csv and .json"
