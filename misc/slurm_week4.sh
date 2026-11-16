#!/bin/bash
#==============================================================================
# SplitNet Week 4 — SLURM submission script for T4 GPU
#
# Submit from the repository root:
#   sbatch misc/slurm_week4.sh
#
# Prerequisites on the cluster:
#   1. Clone the repo and install:  pip install -e ".[figures]"
#   2. Place checkpoint at:         checkpoints/vgg11_bn.pt
#   3. Copy Week 3 decoder weights: checkpoints/week3/*.pt  (10 files)
#   4. Ensure results/week3/run.json is present (committed to git)
#
# After the job finishes, copy results back to your local machine:
#   scp -r <cluster>:<repo>/results/week4 results/
#==============================================================================

#SBATCH --job-name=splitnet-w4
#SBATCH --output=results/week4/slurm-%j.out
#SBATCH --error=results/week4/slurm-%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4

# ── Adjust these for your cluster ──────────────────────────────────────────
# module load cuda/11.8
# module load python/3.10
# ───────────────────────────────────────────────────────────────────────────

set -euo pipefail
mkdir -p results/week4

# Add src to PYTHONPATH so no pip install is required
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

# Activate virtual environment if present (optional)
if [ -d ".venv" ]; then
    source .venv/bin/activate
elif [ -d "venv" ]; then
    source venv/bin/activate
fi

echo "======================================"
echo "SplitNet Week 4 — Final TEST Experiment"
echo "======================================"
echo "Host:       $(hostname)"
echo "Date:       $(date -Iseconds)"
echo "Python:     $(python --version 2>&1)"
echo "PyTorch:    $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA:       $(python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A")')"
echo "Checkpoint: $(ls -lh checkpoints/vgg11_bn.pt 2>/dev/null || echo 'MISSING')"
echo "Decoders:   $(ls checkpoints/week3/*.pt 2>/dev/null | wc -l) files"
echo "======================================"

# Stage 0a: Download VGG11-BN checkpoint if missing
if [ ! -f "checkpoints/vgg11_bn.pt" ]; then
    echo ""
    echo "=== Stage 0a: Downloading VGG11-BN checkpoint ==="
    python misc/download_checkpoint.py
fi

# Stage 0b: Train Week 3 decoders if missing (since .pt checkpoints are git-ignored)
if [ "$(ls checkpoints/week3/*.pt 2>/dev/null | wc -l)" -lt 10 ]; then
    echo ""
    echo "=== Stage 0b: Training Week 3 decoders on GPU (seed 303) ==="
    mkdir -p checkpoints/week3 results/tmp/week3_slurm
    python -m splitnet.week3 \
        --checkpoint checkpoints/vgg11_bn.pt \
        --output results/tmp/week3_slurm \
        --decoder-dir checkpoints/week3 \
        --device cuda \
        --threads 4
    echo "Decoders ready: $(ls checkpoints/week3/*.pt 2>/dev/null | wc -l) files"
fi

# Preflight check
python -c "
from splitnet.week4 import load_week3_config
scales, levels, width = load_week3_config('results/week3/run.json')
print(f'Week 3 config OK: levels={levels}, width={width}')
print(f'Scales: {scales}')
"

echo ""
echo "=== Stage 1: Accuracy sweep + reconstruction evaluation ==="
python -m splitnet.week4 \
    --checkpoint checkpoints/vgg11_bn.pt \
    --decoder-dir checkpoints/week3 \
    --week3-run results/week3/run.json \
    --output results/week4 \
    --device cuda \
    --threads 4 \
    --batch-size 128 \
    --recon-count 512

echo ""
echo "=== Stage 2: Generate figures ==="
if python -c "import matplotlib" 2>/dev/null; then
    python -m splitnet.figures \
        --results-dir results/week4 \
        --output results/week4/figures
else
    echo "Notice: matplotlib not installed on server (running headless without figures extra)."
    echo "All numerical results (accuracy_sweep.csv, reconstruction_metrics.csv, run.json) are complete."
    echo "You can generate the plots on your local laptop using:"
    echo "  python -m splitnet.figures --results-dir results/week4 --output results/week4/figures"
fi

echo ""
echo "======================================"
echo "Week 4 complete. Results in results/week4/"
echo "Exit code: $?"
echo "======================================"
ls -lh results/week4/
ls -lh results/week4/figures/ 2>/dev/null || true
