#!/usr/bin/env bash
set -eo pipefail
export SEC3_ROOT="${SEC3_ROOT:-$(pwd)}"
cd "$SEC3_ROOT"
source env.sh

ACT="${1:-qwen3-32b}"
SHARD="${2:-0/2}"
case "$ACT" in
  qwen3-32b|qwen2.5-32b-inst|r1-qwen-32b|qwq-32b)
    $PY exp1a_kpm_factorial.py --stage factorial --model "$ACT" --n-sup 300 --shard "$SHARD" --out results/exp1a_rebuild
    ;;
  validity-8b)
    $PY exp1a_kpm_factorial.py --stage validity --model qwen3-8b --n-sup 200 --out results/exp1a_rebuild
    ;;
  validity-32b)
    $PY exp1a_kpm_factorial.py --stage validity --model qwen3-32b --n-sup 200 --out results/exp1a_rebuild
    ;;
  merge-all)
    for m in qwen3-8b llama3.1-8b qwen3-32b qwen2.5-32b-inst r1-qwen-32b qwq-32b; do
      $PY exp1a_kpm_factorial.py --stage merge --model "$m" --out results/exp1a_rebuild || true
    done
    ;;
esac
