#!/usr/bin/env bash
set -eo pipefail
echo "=== Qwen3-32B Exp 5 ==="
$PY exp5_mon_subspace.py --model qwen3-32b --out results/qwen3-32b_exp5 --n-probs 80 --k-mc 6 --n-nf 100 --budget 45
echo "=== Qwen3-32B Exp 2 ==="
$PY exp2_asym_steering.py --model qwen3-32b --mctrl-npz results/qwen3-32b_exp1/m_ctrl.npz --mmon-npz results/qwen3-32b_exp5/m_mon.npz --out results/qwen3-32b_exp2 --n-gpqa 36 --n-math 36 --max-new 640
echo "=== Qwen3-32B Exp 6 ==="
$PY exp6_transfer.py --model qwen3-32b --within-mctrl results/qwen3-32b_exp1/m_ctrl.npz --out results/qwen3-32b_exp6 --n-eval 24 --max-new 640
