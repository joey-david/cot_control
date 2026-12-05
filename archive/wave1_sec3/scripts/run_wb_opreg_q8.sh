#!/usr/bin/env bash
set -eo pipefail
export SEC3_ROOT="${SEC3_ROOT:-$(pwd)}"
cd "$SEC3_ROOT"
source env.sh

# Job 2a: Qwen3-8B Held-Out Keyword-Lemma Operator Regression + grad_neg_dose
$PY -u exp_operator_regression.py --model qwen3-8b --layers 25 28 --max-events 1200 --out results/exp_opreg
