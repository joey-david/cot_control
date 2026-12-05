#!/usr/bin/env bash
set -eo pipefail
for mk in llama3.1-8b qwen3-8b; do
  $PY sections/02_context_selection_and_transfer/exp_polysemy_behavior.py --model "$mk" --split dev --regions think answer --out results/sec02_polysemy
  $PY sections/02_context_selection_and_transfer/exp_polysemy_behavior.py --model "$mk" --split heldout --regions think answer --out results/sec02_polysemy
  $PY sections/02_context_selection_and_transfer/exp_polysemy_behavior.py --model "$mk" --split heldout --unseen-paraphrase --regions think --out results/sec02_polysemy
done
