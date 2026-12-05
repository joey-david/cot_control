#!/usr/bin/env bash
set -eo pipefail
echo "--- [sm_b] Exp 3/4 smoke ---"
$PY exp3_4_channel_dissoc.py --smoke --model qwen3-1.7b --pair-model llama3.1-8b --out results/smoke_exp34
echo "--- [sm_b] Exp 6 smoke ---"
$PY exp6_transfer.py --smoke --model qwen3-1.7b --out results/smoke_exp6
echo "--- [sm_b] Exp 8 smoke ---"
$PY exp8_meta_rl.py --smoke --model qwen3-1.7b --out results/smoke_exp8
echo "--- [sm_b] ALL DONE ---"
