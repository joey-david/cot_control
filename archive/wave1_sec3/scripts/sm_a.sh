#!/usr/bin/env bash
set -eo pipefail
echo "--- [sm_a] Exp 1 smoke ---"
$PY exp1_boundary_patch.py --smoke --model qwen3-1.7b --out results/smoke_exp1
echo "--- [sm_a] Exp 5 smoke ---"
$PY exp5_mon_subspace.py --smoke --model qwen3-1.7b --out results/smoke_exp5
echo "--- [sm_a] Exp 2 smoke ---"
$PY exp2_asym_steering.py --smoke --model qwen3-1.7b --mctrl-npz results/smoke_exp1/m_ctrl.npz --mmon-npz results/smoke_exp5/m_mon.npz --out results/smoke_exp2
echo "--- [sm_a] Exp 7 smoke ---"
$PY exp7_subspace_rlvr.py --smoke --model qwen3-1.7b --arm mctrl_kl --mctrl-npz results/smoke_exp1/m_ctrl.npz --out results/smoke_exp7
echo "--- [sm_a] ALL DONE ---"
