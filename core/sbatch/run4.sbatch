#!/usr/bin/env bash
# 4-GPU H100 node runner (submit from repo root): LIST=lists/foo.txt sbatch -J jz_batch core/sbatch/run4.sbatch
#SBATCH --account=tff@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=96
#SBATCH --hint=nomultithread
#SBATCH --time=01:58:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
set -o pipefail
export COT_ROOT=${SLURM_SUBMIT_DIR}
export SEC3_ROOT=${COT_ROOT}
cd "$COT_ROOT"
mkdir -p logs results
source core/env.sh
echo "== $SLURM_JOB_NAME list $LIST on $(hostname) job $SLURM_JOB_ID start $(date)"
i=0
while IFS= read -r cmd; do
  [[ -z "$cmd" || "$cmd" == \#* ]] && continue
  echo "g$i: $cmd"
  ( export CUDA_VISIBLE_DEVICES=$i OMP_NUM_THREADS=12 MASTER_PORT=$((29500+i)); eval "$cmd" ) > logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}-g$i.out 2>&1 &
  i=$((i+1))
done < "$LIST"
wait
echo "== end $(date)"
