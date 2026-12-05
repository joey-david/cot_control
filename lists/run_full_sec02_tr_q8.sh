#!/usr/bin/env bash
set -eo pipefail
$PY sections/02_context_selection_and_transfer/exp_context_transplant.py --model qwen3-8b --heldout --out results/sec02_transplant
$PY sections/02_context_selection_and_transfer/exp_transfer_gen.py --model qwen3-8b --sites-json results/sec02_transplant/qwen3-8b_heldout_transplant.json --out results/sec02_transfer
