#!/usr/bin/env bash
set -eo pipefail
export SEC3_ROOT="${SEC3_ROOT:-$(pwd)}"
cd "$SEC3_ROOT"
source env.sh

# Job 6': Extend GSM8K RLVR to 140 steps (~KL 0.026) + eval with no-inst control
mkdir -p results/exp_gsm_140
$PY -u exp7_8_rlvr.py --mode gate --model llama3.1-8b --arm std_grpo \
  --dataset gsm8k --seed 0 --lr 3.5e-5 --steps 140 --save-steps 35 \
  --max-comp-len 512 --num-gen 8 --use-vllm --tag _gsm140 \
  --out results/exp_gsm_140

$PY -u eval_rl_vllm.py --model llama3.1-8b \
  --ckpt-dirs results/exp_gsm_140/ckpt_gate_llama3.1-8b_std_grpo_s0_gsm140@35,70,105,140 \
  --n-math 200 --n-ifeval 200 --n-gsm 500 --no-openr1-cal --eval-no-inst \
  --out results/exp_gsm_140/eval_gsm_140.json
