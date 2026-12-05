#!/usr/bin/env bash
set -eo pipefail
echo "=== Qwen3-32B Exp 3/4 ==="
$PY exp3_4_channel_dissoc.py --model qwen3-32b --pair-model llama3.1-8b --out results/qwen3-32b_exp34 --n-traces 28 --n-nf-sents 8 --n-nf-turns 8 --budget 100
