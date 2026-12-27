#!/bin/bash
#SBATCH --time=6:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --account=CHEN_CUI
#SBATCH --output=output_%j.log

set -euo pipefail

# Submit from the repository root after syncing the Python environment with the io extra.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
example=${1:-star}
if (( $# )); then shift; fi
exec uv run --no-sync python -u "examples/$example/main.py" "$@"
