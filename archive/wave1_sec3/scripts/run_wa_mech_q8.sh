#!/usr/bin/env bash
set -eo pipefail
export SEC3_ROOT="${SEC3_ROOT:-$(pwd)}"
cd "$SEC3_ROOT"
source env.sh

# Job 1a: Qwen3-8B Causal Mechanism (equal-length KV-span mixing, replace5L vs add5L, grad vs rank R)
$PY -u exp_causal_mechanism.py --model qwen3-8b --n-items 64 --out results/exp_mech
