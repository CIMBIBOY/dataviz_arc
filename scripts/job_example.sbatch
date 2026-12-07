#!/bin/bash
# Example Slurm job for the full recomputation (one GPU; all five models are loaded one at a time).
# Replace every <...> placeholder. The model part took about 5 minutes for 600 frames on one data-centre GPU;
# reading the 60 raw CitrusFarm bags adds roughly 45 s per bag, spread over the CPU workers (~10 min with 5).
#SBATCH --job-name=depthdash
#SBATCH --partition=<gpu-partition>
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=<log-dir>/depthdash_%j.out
set -euo pipefail

source <path-to-venv>/bin/activate
export DEPTHDASH_TARTANGROUND=<raw-tartanground-root>
export DEPTHDASH_CITRUSFARM=<raw-citrusfarm-root>
export DEPTHDASH_DA2_REPO=<clone-of-Depth-Anything-V2>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT=<output-dir>

cd <repo-dir>
python scripts/compute.py --out "$OUT/run" --workers 5
python scripts/compute_q6.py --out "$OUT/q6"
