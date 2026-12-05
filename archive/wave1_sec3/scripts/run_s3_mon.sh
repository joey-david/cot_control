#!/usr/bin/env bash
set -eo pipefail
export SEC3_ROOT="${SEC3_ROOT:-$(pwd)}"
cd "$SEC3_ROOT"
source env.sh

STAGE="${1:-mc}"
$PY exp3_4_mon_rebuild.py --stage "$STAGE" --model-a qwen3-8b --model-b qwen3-14b --base-model qwen3-8b-base --n-probs 240 --out results/exp34_rebuild
