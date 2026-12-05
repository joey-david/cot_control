#!/usr/bin/env bash
set -eo pipefail
echo "--- [sm_all] Exp 1 smoke ---"
$PY exp1_boundary_patch.py --smoke --model qwen3-1.7b --out results/smoke_exp1
echo "--- [sm_all] Exp 5 smoke ---"
$PY exp5_mon_subspace.py --smoke --model qwen3-1.7b --out results/smoke_exp5
echo "--- [sm_all] Exp 2 smoke ---"
$PY exp2_asym_steering.py --smoke --model qwen3-1.7b --mctrl-npz results/smoke_exp1/m_ctrl.npz --mmon-npz results/smoke_exp5/m_mon.npz --out results/smoke_exp2
echo "--- [sm_all] Exp 3/4 smoke ---"
$PY exp3_4_channel_dissoc.py --smoke --model qwen3-1.7b --pair-model llama3.1-8b --out results/smoke_exp34
echo "--- [sm_all] Exp 6 smoke ---"
$PY exp6_transfer.py --smoke --model qwen3-1.7b --out results/smoke_exp6
echo "--- [sm_all] Exp 7 smoke ---"
$PY exp7_subspace_rlvr.py --smoke --model qwen3-1.7b --arm mctrl_kl --mctrl-npz results/smoke_exp1/m_ctrl.npz --out results/smoke_exp7
echo "--- [sm_all] Exp 8 smoke ---"
$PY exp8_meta_rl.py --smoke --model qwen3-1.7b --out results/smoke_exp8
echo "--- [sm_all] ALL 8 EXPS SMOKE PASSED ---"
