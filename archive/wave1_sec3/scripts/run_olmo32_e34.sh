#!/usr/bin/env bash
set -eo pipefail
echo "=== OLMo-3-32B-Think Exp 3/4 (with OLMo-3.1-32B-Instruct fixed-text control) ==="
$PY exp3_4_channel_dissoc.py --model olmo3-32b-think --pair-model llama3.1-8b --fixed-text-peer olmo3.1-32b-inst --out results/olmo3-32b_exp34 --n-traces 24 --n-nf-sents 6 --n-nf-turns 6 --budget 100
