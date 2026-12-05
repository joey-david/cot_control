#!/usr/bin/env bash
set -eo pipefail
export SEC3_ROOT="${SEC3_ROOT:-$(pwd)}"
cd "$SEC3_ROOT"
source env.sh

# Job 7: No-instruction baseline + clean single-BOS TokensPrompt eval across key checkpoints
mkdir -p results/exp_wb_eval
$PY -u eval_rl_vllm.py --model llama3.1-8b \
  --ckpt-dirs \
    results/exp_gsm_pilot/ckpt_gate_llama3.1-8b_std_grpo_s0_gsmpilot@60 \
    results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s0@50,100,150 \
    results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_mctrl_comp_reg_s0@150 \
  --n-math 200 --n-ifeval 200 --n-gsm 500 --no-openr1-cal --no-hf --eval-no-inst \
  --out results/exp_wb_eval/job7_noinst_cleanbos.json
