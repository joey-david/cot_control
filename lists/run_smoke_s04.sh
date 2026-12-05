#!/usr/bin/env bash
set -eo pipefail
export VLLM_WORKER_MULTIPROC_METHOD=spawn
$PY sections/04_cheap_control_restoration/exp_cheap_restoration.py --model llama3.1-8b --out results/smoke_new/s04_v3 --mode all --smoke
