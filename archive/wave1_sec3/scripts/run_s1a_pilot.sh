#!/usr/bin/env bash
set -eo pipefail
export SEC3_ROOT="${SEC3_ROOT:-$(pwd)}"
cd "$SEC3_ROOT"
source env.sh

$PY exp1a_kpm_factorial.py --stage pilot --model qwen3-8b --alt-model qwq-32b --n-sup 300 --n-style 120 --out results/exp1a_rebuild
