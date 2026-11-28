#!/usr/bin/env bash
# One node, 4 H100s, 4 independent runs. Each line of $LIST is a shell command run with one GPU.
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
export PILOT_ROOT=${SLURM_SUBMIT_DIR}
cd $PILOT_ROOT
source env.sh
echo "== $SLURM_JOB_NAME list $LIST on $(hostname) job $SLURM_JOB_ID start $(date)"
i=0
while IFS= read -r cmd; do
  [[ -z "$cmd" || "$cmd" == \#* ]] && continue
  echo "g$i: $cmd"
  ( export CUDA_VISIBLE_DEVICES=$i OMP_NUM_THREADS=12; eval "$cmd" ) > logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}-g$i.out 2>&1 &
  i=$((i+1))
done < "$LIST"
( while sleep 600; do echo "hb $(date +%H:%M) $(grep -h "ckpt t=" logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}-g*.out 2>/dev/null | wc -l) ckpts"; done ) &
HB=$!
wait $(jobs -p | grep -v "^$HB$")
kill $HB 2>/dev/null
echo "== end $(date)"
