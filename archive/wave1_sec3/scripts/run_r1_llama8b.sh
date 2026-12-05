#!/usr/bin/env bash
set -eo pipefail
echo "=== R1-Distill-Llama-8B Exp 1 ==="
$PY exp1_boundary_patch.py --model r1-llama-8b --out results/r1-llama-8b_exp1 --n-per-domain 48 --n-eval 16 --max-tokens 1200 --budget 35
echo "=== R1-Distill-Llama-8B Exp 3/4 (fixed-text peer Llama-3.1-8B-Instruct) ==="
$PY exp3_4_channel_dissoc.py --model r1-llama-8b --pair-model qwen2.5-7b-inst --fixed-text-peer llama3.1-8b --out results/r1-llama-8b_exp34 --n-traces 24 --n-nf-sents 6 --n-nf-turns 6 --budget 50
