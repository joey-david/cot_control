#!/usr/bin/env bash
set -eo pipefail
export SEC3_ROOT="${SEC3_ROOT:-$(pwd)}"
cd "$SEC3_ROOT"
source env.sh

# Job 2b: Llama-3.1-8B Held-Out Keyword-Lemma Operator Regression + grad_neg_dose
$PY -u exp_operator_regression.py --model llama3.1-8b --layers 22 29 --max-events 1200 --out results/exp_opreg
