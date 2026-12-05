#!/usr/bin/env bash
set -eo pipefail
echo "=== Qwen3-32B Exp 1 ==="
$PY exp1_boundary_patch.py --model qwen3-32b --out results/qwen3-32b_exp1 --n-per-domain 60 --n-eval 18 --max-tokens 1536 --budget 95
