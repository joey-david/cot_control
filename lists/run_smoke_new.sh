#!/usr/bin/env bash
set -eo pipefail
echo "=== [1/6] Smoke Section 01: exp_opreg_repaired ==="
$PY sections/01_localization_and_repair/exp_opreg_repaired.py --model llama3.1-8b --out results/smoke_new/sec01 --smoke
echo "=== [2/6] Smoke Section 02: exp_polysemy_behavior ==="
$PY sections/02_context_selection_and_transfer/exp_polysemy_behavior.py --model llama3.1-8b --split dev --out results/smoke_new/sec02_beh --smoke
echo "=== [3/6] Smoke Section 02: exp_context_transplant ==="
$PY sections/02_context_selection_and_transfer/exp_context_transplant.py --model llama3.1-8b --out results/smoke_new/sec02_tr --smoke
echo "=== [4/6] Smoke Section 02: exp_transfer_gen ==="
$PY sections/02_context_selection_and_transfer/exp_transfer_gen.py --model llama3.1-8b --sites-json results/smoke_new/sec02_tr/llama3.1-8b_dev_transplant.json --out results/smoke_new/sec02_gen --smoke
echo "=== [5/6] Smoke Section 03: exp_rlvr_writer_reader ==="
$PY sections/03_posttraining_and_rlvr_erosion/exp_rlvr_writer_reader.py --model llama3.1-8b --out results/smoke_new/sec03_wr --smoke
echo "=== [6/6] Smoke Section 04: exp_cheap_restoration ==="
$PY sections/04_cheap_control_restoration/exp_cheap_restoration.py --model llama3.1-8b --out results/smoke_new/sec04_rest --smoke
echo "=== ALL 6 SMOKE TESTS COMPLETED ==="
