#!/usr/bin/env bash
# One pilot = one H100 for ~1 hour of compute. EXP=E1 sbatch -J pE1 run.sbatch
#SBATCH --account=tff@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=01:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
set -eo pipefail
export PILOT_ROOT=${SLURM_SUBMIT_DIR}
cd $PILOT_ROOT
source env.sh
export OUT=$PILOT_ROOT/results/${EXP}
mkdir -p $OUT
echo "== $EXP on $(hostname) job $SLURM_JOB_ID start $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
bash exps/${EXP}.sh
echo "== $EXP end $(date)"
