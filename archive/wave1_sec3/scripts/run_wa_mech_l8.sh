#!/usr/bin/env bash
set -eo pipefail
export SEC3_ROOT="${SEC3_ROOT:-$(pwd)}"
cd "$SEC3_ROOT"
source env.sh

# Job 1b: Llama-3.1-8B Causal Mechanism (equal-length KV-span mixing, replace5L vs add5L, grad vs rank R at L23 & L30)
$PY -u exp_causal_mechanism.py --model llama3.1-8b --n-items 64 --out results/exp_mech
