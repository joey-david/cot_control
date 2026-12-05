#!/usr/bin/env bash
set -eo pipefail
$PY sections/03_posttraining_and_rlvr_erosion/exp_rlvr_writer_reader.py --model llama3.1-8b --out results/sec03_rlvr_wr
$PY sections/04_cheap_control_restoration/exp_cheap_restoration.py --model llama3.1-8b --out results/sec04_restoration --cal-steps 40
