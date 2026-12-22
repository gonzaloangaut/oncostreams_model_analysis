#!/usr/bin/env bash
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=00:59:00
#SBATCH --output=activity_mechanics_%j.out
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
PYTHON_BIN=${PYTHON_BIN:-$HOME/miniconda3/envs/oncostreams/bin/python}
JOB=${1:-$HOME/activity_intervention/global_pilot_v2_replay/job_450387}
OUT=${2:-$HOME/activity_intervention/processed/job_450387/mechanical_collective}
srun "$PYTHON_BIN" -u "$SLURM_SUBMIT_DIR/scripts/process_mechanical_collective.py" --job "$JOB" --out "$OUT" --workers "${ACTIVITY_WORKERS:-16}"
