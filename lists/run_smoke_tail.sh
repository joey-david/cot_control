#!/usr/bin/env bash
set -eo pipefail
echo "=== [B] Smoke Section 03: exp_rlvr_writer_reader (all 4 endpoints) ==="
$PY sections/03_posttraining_and_rlvr_erosion/exp_rlvr_writer_reader.py --model llama3.1-8b --out results/smoke_new/sec03_wr --smoke
echo "=== [C] Smoke Section 04: exp_cheap_restoration ==="
$PY sections/04_cheap_control_restoration/exp_cheap_restoration.py --model llama3.1-8b --out results/smoke_new/sec04_rest --smoke
echo "=== TAIL SMOKE COMPLETED ==="
