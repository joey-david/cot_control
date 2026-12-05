#!/usr/bin/env bash
set -eo pipefail
FJ=results/qwen3-8b_exp34/foreign_llama3.1-8b.jsonl
for spec in "mctrl_kl 0.1" "mctrl_kl 0.5"; do
  set -- $spec
  echo "=== Exp 7 Qwen3-8B arm=$1 lam=$2 ==="
  $PY exp7_subspace_rlvr.py --model qwen3-8b --lora --arm $1 --lam $2 --mctrl-npz results/qwen3-8b_exp1/m_ctrl.npz --foreign-jsonl "$FJ" --out results/qwen3-8b_exp7 --steps 24 --eval-every 8 --P 6 --G 4 --max-new 512 --eval-max-new 896
done
