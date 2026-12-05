#!/usr/bin/env bash
set -eo pipefail
export SEC3_ROOT="${SEC3_ROOT:-$(pwd)}"
cd "$SEC3_ROOT"
source env.sh

$PY -u exp_causal_mechanism.py --model qwen3-8b --smoke --out results/smoke_wa
$PY -u exp_weights_x_text.py --model llama3.1-8b \
  --ckpts W_150=results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s0/checkpoint-150 \
  --smoke --out results/smoke_wa/wxt_smoke.json
$PY -u eval_rl_vllm.py --model llama3.1-8b \
  --ckpt-dirs results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s0@150 \
  --n-math 8 --n-ifeval 8 --n-gsm 8 --no-openr1-cal --no-hf \
  --out results/smoke_wa/eval_smoke.json
$PY -u exp7_8_rlvr.py --mode gate --model llama3.1-8b --arm std_grpo \
  --dataset gsm8k --use-vllm --smoke --out results/smoke_wa
