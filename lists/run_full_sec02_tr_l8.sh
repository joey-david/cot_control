#!/usr/bin/env bash
set -eo pipefail
$PY sections/02_context_selection_and_transfer/exp_context_transplant.py --model llama3.1-8b --heldout --out results/sec02_transplant
$PY sections/02_context_selection_and_transfer/exp_transfer_gen.py --model llama3.1-8b --sites-json results/sec02_transplant/llama3.1-8b_heldout_transplant.json --out results/sec02_transfer
