#!/usr/bin/env bash
set -eo pipefail
FJ=results/qwen3-32b_exp34/foreign_llama3.1-8b.jsonl
for spec in "std_grpo 0.0" "rand_kl 0.3" "mctrl_kl 0.3"; do
  set -- $spec
  echo "=== Exp 7 Qwen3-32B arm=$1 lam=$2 ==="
  $PY exp7_subspace_rlvr.py --model qwen3-32b --lora --shared-ref --arm $1 --lam $2 --mctrl-layer d50 --train-domain gsm --foreign-jsonl "$FJ" --out results/qwen3-32b_exp7 --steps 16 --eval-every 8 --P 4 --G 4 --max-new 640 --eval-max-new 1152 --n-gsm 16 --n-math 16 --n-ctrl-per-dom 16 --no-pass4
done
