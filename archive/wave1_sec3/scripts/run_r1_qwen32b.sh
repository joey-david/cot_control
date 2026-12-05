#!/usr/bin/env bash
set -eo pipefail
echo "=== R1-Distill-Qwen-32B Exp 3/4 (fixed-text peer Qwen2.5-32B-Instruct) ==="
$PY exp3_4_channel_dissoc.py --model r1-qwen-32b --pair-model llama3.1-8b --fixed-text-peer qwen2.5-32b-inst --out results/r1-qwen-32b_exp34 --n-traces 24 --n-nf-sents 6 --n-nf-turns 6 --budget 90
