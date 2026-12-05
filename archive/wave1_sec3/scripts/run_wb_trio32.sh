#!/usr/bin/env bash
set -eo pipefail
export SEC3_ROOT="${SEC3_ROOT:-$(pwd)}"
cd "$SEC3_ROOT"
source env.sh

# Job 3: 32B Trio (Qwen2.5-32B-Inst, R1-Qwen-32B, QwQ-32B) Writer x Reader Swap & Spectral Audit
$PY -u exp_32b_trio.py --max-events 550 --n-patch 72 --out results/exp_trio
