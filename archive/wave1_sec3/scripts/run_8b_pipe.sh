#!/usr/bin/env bash
set -eo pipefail
echo "=== Qwen3-8B Exp 1 ==="
$PY exp1_boundary_patch.py --model qwen3-8b --out results/qwen3-8b_exp1 --n-per-domain 75 --n-eval 20 --max-tokens 1536 --budget 40
echo "=== Qwen3-8B Exp 5 ==="
$PY exp5_mon_subspace.py --model qwen3-8b --out results/qwen3-8b_exp5 --n-probs 120 --k-mc 8 --n-nf 150 --budget 30
echo "=== Qwen3-8B Exp 2 ==="
$PY exp2_asym_steering.py --model qwen3-8b --mctrl-npz results/qwen3-8b_exp1/m_ctrl.npz --mmon-npz results/qwen3-8b_exp5/m_mon.npz --out results/qwen3-8b_exp2 --n-gpqa 60 --n-math 60 --max-new 768
echo "=== Qwen3-8B Exp 6 ==="
$PY exp6_transfer.py --model qwen3-8b --within-mctrl results/qwen3-8b_exp1/m_ctrl.npz --out results/qwen3-8b_exp6 --n-eval 36 --max-new 768
echo "=== Qwen3-8B PIPE DONE ==="
