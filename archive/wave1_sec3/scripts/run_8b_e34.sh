#!/usr/bin/env bash
set -eo pipefail
echo "=== Qwen3-8B Exp 3/4 ==="
$PY exp3_4_channel_dissoc.py --model qwen3-8b --pair-model llama3.1-8b --out results/qwen3-8b_exp34 --n-traces 36 --n-nf-sents 10 --n-nf-turns 10 --budget 50
echo "=== Qwen3-14B Exp 3/4 ==="
$PY exp3_4_channel_dissoc.py --model qwen3-14b --pair-model llama3.1-8b --out results/qwen3-14b_exp34 --n-traces 32 --n-nf-sents 8 --n-nf-turns 8 --budget 55
echo "=== 8B + 14B Exp 3/4 DONE ==="
