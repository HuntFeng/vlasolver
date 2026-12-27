#!/bin/bash
#SBATCH --time=6:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --account=CHEN_CUI
#SBATCH --output=output_%j.log

set -euo pipefail

# Submit from the repository root after configuring the native build.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
build_dir=${VLASOLVER_BUILD_DIR:-build-native-cuda}
example=${1:-star}
input=${2:-examples/$example/input.ini}

cmake --build "$build_dir" --target "$example" --parallel "${SLURM_CPUS_PER_TASK:-4}"
exec stdbuf -oL -eL "$build_dir/$example" "$input"
