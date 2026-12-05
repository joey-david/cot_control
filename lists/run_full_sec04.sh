#!/usr/bin/env bash
set -eo pipefail
export VLLM_WORKER_MULTIPROC_METHOD=spawn
$PY sections/04_cheap_control_restoration/exp_cheap_restoration.py --model llama3.1-8b --out results/sec04_restoration --mode ablation --cal-steps 80 --n-seq 80 --lr 6e-5 --rule-w 0.9
