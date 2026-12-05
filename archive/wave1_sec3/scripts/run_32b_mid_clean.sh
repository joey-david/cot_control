#!/usr/bin/env bash
set -eo pipefail
echo "=== Qwen3-32B Exp 1 Mid-Band Non-Destructive Steering (0.08) ==="
$PY exp1_boundary_patch.py --stage midsteer --model qwen3-32b --out results/qwen3-32b_exp1 --n-per-domain 60 --n-eval 16 --steer-frac 0.08 --max-tokens 1024
echo "=== Qwen3-32B Exp 2 Strictly Orthogonal Non-Destructive (0.08, viab) ==="
$PY exp2_asym_steering.py --model qwen3-32b --mctrl-npz results/qwen3-32b_exp1/m_ctrl.npz --mmon-npz results/qwen3-32b_exp5/m_mon.npz --out results/qwen3-32b_exp2_clean --n-gpqa 36 --n-math 36 --steer-frac 0.08 --mon-key viab --max-new 1024
echo "=== Qwen3-32B Exp 6 Pure Boundary Non-Reasoning Transfer (0.10) ==="
$PY exp6_transfer.py --model qwen3-32b --within-mctrl results/qwen3-32b_exp1/m_ctrl.npz --mmon-npz results/qwen3-32b_exp5/m_mon.npz --out results/qwen3-32b_exp6_clean --n-eval 24 --steer-frac 0.10 --max-new 1024
