#!/usr/bin/env bash
set -eo pipefail
export SEC3_ROOT="${SEC3_ROOT:-$(pwd)}"
cd "$SEC3_ROOT"
source env.sh

STAGE="${1:-patch}"
MODEL="${2:-qwen3-8b}"
OUT="${3:-results/exp1b_256_rebuild}"
$PY exp1b_2_5_6_causal.py --stage "$STAGE" --model "$MODEL" --exp1a-dir results/exp1a_rebuild --exp34-dir results/exp34_rebuild --out "$OUT"
