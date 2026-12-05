#!/usr/bin/env bash
set -eo pipefail
export SEC3_ROOT="${SEC3_ROOT:-$(pwd)}"
cd "$SEC3_ROOT"
source env.sh

# Job 4: 5x5 Weights x Text Factorial Decomposition on Llama-3.1-8B std_grpo(0,50,100,150) + mctrl(150)
$PY -u exp_weights_x_text.py --model llama3.1-8b --n-items 100 \
  --ckpts \
    W_50=results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s0/checkpoint-50 \
    W_100=results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s0/checkpoint-100 \
    W_150=results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s0/checkpoint-150 \
    W_m150=results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_mctrl_comp_reg_s0/checkpoint-150 \
  --out results/exp_wxt_llama_s0.json
