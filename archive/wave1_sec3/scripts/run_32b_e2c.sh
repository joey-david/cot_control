#!/usr/bin/env bash
set -eo pipefail
echo "=== Qwen3-32B Exp 2 Strictly Orthogonal Non-Destructive (0.08, viab) ==="
$PY exp2_asym_steering.py --model qwen3-32b --mctrl-npz results/qwen3-32b_exp1/m_ctrl.npz --mmon-npz results/qwen3-32b_exp5/m_mon.npz --out results/qwen3-32b_exp2_clean --n-gpqa 36 --n-math 36 --steer-frac 0.08 --mon-key viab --max-new 1024
