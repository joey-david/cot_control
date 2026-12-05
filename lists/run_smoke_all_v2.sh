#!/usr/bin/env bash
set -eo pipefail
export VLLM_WORKER_MULTIPROC_METHOD=spawn
$PY sections/01_localization_and_repair/exp_opreg_repaired.py --model llama3.1-8b --out results/smoke_new/s01 --smoke
$PY sections/02_context_selection_and_transfer/exp_polysemy_behavior.py --model llama3.1-8b --split dev --regions think --out results/smoke_new/s02 --smoke
$PY sections/02_context_selection_and_transfer/exp_context_transplant.py --model llama3.1-8b --heldout --out results/smoke_new/s02 --smoke
$PY sections/03_posttraining_and_rlvr_erosion/exp_rlvr_writer_reader.py --model llama3.1-8b --out results/smoke_new/s03 --smoke
$PY sections/04_cheap_control_restoration/exp_cheap_restoration.py --model llama3.1-8b --out results/smoke_new/s04_v3 --mode all --smoke
