#!/usr/bin/env bash
# Single H100 runner (submit from repo root): SCRIPT=sections/01_.../run.sh sbatch -J jz_name core/sbatch/run.sbatch
#SBATCH --account=tff@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=01:55:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
set -eo pipefail
export COT_ROOT=${SLURM_SUBMIT_DIR}
export SEC3_ROOT=${COT_ROOT}
cd "$COT_ROOT"
mkdir -p logs results
source core/env.sh
echo "== $SLURM_JOB_NAME on $(hostname) job $SLURM_JOB_ID start $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [[ -n "${SCRIPT:-}" ]]; then
  bash "$SCRIPT"
else
  eval "$CMD"
fi
echo "== end $(date)"
