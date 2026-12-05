#!/usr/bin/env bash
set -eo pipefail
echo "=== OLMo-3-7B-Think Exp 3/4 (with OLMo-3-7B-Instruct fixed-text control) ==="
$PY exp3_4_channel_dissoc.py --model olmo3-7b-think --pair-model llama3.1-8b --fixed-text-peer olmo3-7b-inst --out results/olmo3-7b_exp34 --n-traces 32 --n-nf-sents 8 --n-nf-turns 8 --budget 55
echo "=== OLMo-3-7B-Think Exp 1 ==="
$PY exp1_boundary_patch.py --model olmo3-7b-think --out results/olmo3-7b_exp1 --n-per-domain 60 --n-eval 16 --max-tokens 1536 --budget 45
echo "=== OLMo-3-7B DONE ==="
