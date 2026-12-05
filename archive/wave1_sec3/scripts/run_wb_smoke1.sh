#!/usr/bin/env bash
set -eo pipefail
export SEC3_ROOT="${SEC3_ROOT:-$(pwd)}"
cd "$SEC3_ROOT"
source env.sh

$PY -u eval_rl_vllm.py --model llama3.1-8b \
  --ckpt-dirs results/exp_gsm_pilot/ckpt_gate_llama3.1-8b_std_grpo_s0_gsmpilot@60 \
  --n-math 8 --n-ifeval 8 --n-gsm 8 --no-openr1-cal --no-hf --eval-no-inst \
  --out results/smoke_wb/eval_noinst_smoke.json

$PY -u exp_operator_regression.py --model qwen3-8b --smoke --out results/smoke_wb
