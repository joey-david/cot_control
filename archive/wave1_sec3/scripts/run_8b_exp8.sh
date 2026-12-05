#!/usr/bin/env bash
set -eo pipefail
FJ=results/qwen3-8b_exp34/foreign_llama3.1-8b.jsonl
for arm in std_grpo meta_rl; do
  echo "=== Exp 8 Qwen3-8B arm=$arm ==="
  $PY exp8_meta_rl.py --model qwen3-8b --lora --arm $arm --foreign-jsonl "$FJ" --out results/qwen3-8b_exp8 --steps 24 --eval-every 8 --P 6 --G 4 --max-new 448 --eval-max-new 896
done
