#!/usr/bin/env bash
set -eo pipefail
export SEC3_ROOT="${SEC3_ROOT:-$(pwd)}"
cd "$SEC3_ROOT"
source env.sh

# Job 0: Re-score Wave 1 & Wave 2 Llama checkpoints with prefilled span split + lowercase opportunity rate + GSM8K test
$PY -u eval_rl_vllm.py --model llama3.1-8b \
  --ckpt-dirs \
    results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s0@50,100,150 \
    results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s1@150 \
    results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s0_lr18@150 \
    results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s0_lr22@150 \
    results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_mctrl_comp_reg_s0@150 \
    results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_mctrl_comp_reg_s1@150 \
    results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_mctrl_comp_reg_s0_l23@150 \
    results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_rand_matched_reg_s0@150 \
    results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_completion_kl_s0@150 \
    results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_behav_tf_reg_s0@150 \
    results/exp78_s5_llama/ckpt_exp8_llama3.1-8b_ctrl_only_s0@150 \
  --n-math 200 --n-ifeval 200 --n-gsm 500 --no-openr1-cal --no-hf \
  --out results/exp78_s5_llama/eval_n200_waveA_rescore.json
