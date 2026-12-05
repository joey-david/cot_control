#!/usr/bin/env bash
set -eo pipefail
echo "--- [sm_rl] Exp 7 smoke (LoRA + grad_ckpt) ---"
$PY exp7_subspace_rlvr.py --smoke --model qwen3-1.7b --lora --arm mctrl_kl --mctrl-npz results/smoke_exp1/m_ctrl.npz --out results/smoke_exp7
echo "--- [sm_rl] Exp 8 smoke (LoRA + grad_ckpt) ---"
$PY exp8_meta_rl.py --smoke --model qwen3-1.7b --lora --out results/smoke_exp8
echo "--- [sm_rl] RL SMOKE PASSED ---"
