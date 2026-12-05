#!/usr/bin/env bash
set -eo pipefail
export SEC3_ROOT="${SEC3_ROOT:-$(pwd)}"
cd "$SEC3_ROOT"
source env.sh

# Job 5: Llama-3.1-8B 60-step GSM8K RLVR Pilot + N=500 GSM8K test & N=200 Think-IFEval eval
mkdir -p results/exp_gsm_pilot
$PY -u exp7_8_rlvr.py --mode gate --model llama3.1-8b --arm std_grpo \
  --dataset gsm8k --seed 0 --lr 3.5e-5 --steps 60 --save-steps 20 \
  --max-comp-len 512 --num-gen 8 --use-vllm --tag _gsmpilot \
  --out results/exp_gsm_pilot

$PY -u eval_rl_vllm.py --model llama3.1-8b \
  --ckpt-dirs results/exp_gsm_pilot/ckpt_gate_llama3.1-8b_std_grpo_s0_gsmpilot@20,40,60 \
  --n-math 200 --n-ifeval 200 --n-gsm 500 --no-openr1-cal \
  --out results/exp_gsm_pilot/eval_gsm_pilot.json
