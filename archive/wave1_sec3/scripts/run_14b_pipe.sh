#!/usr/bin/env bash
set -eo pipefail
echo "=== Qwen3-14B Exp 1 ==="
$PY exp1_boundary_patch.py --model qwen3-14b --out results/qwen3-14b_exp1 --n-per-domain 60 --n-eval 18 --max-tokens 1536 --budget 45
echo "=== Qwen3-14B Exp 5 ==="
$PY exp5_mon_subspace.py --model qwen3-14b --out results/qwen3-14b_exp5 --n-probs 100 --k-mc 8 --n-nf 120 --budget 30
echo "=== Qwen3-14B Exp 2 ==="
$PY exp2_asym_steering.py --model qwen3-14b --mctrl-npz results/qwen3-14b_exp1/m_ctrl.npz --mmon-npz results/qwen3-14b_exp5/m_mon.npz --out results/qwen3-14b_exp2 --n-gpqa 48 --n-math 48 --max-new 768
echo "=== Qwen3-14B Exp 6 ==="
$PY exp6_transfer.py --model qwen3-14b --within-mctrl results/qwen3-14b_exp1/m_ctrl.npz --out results/qwen3-14b_exp6 --n-eval 30 --max-new 768
echo "=== Qwen3-14B PIPE DONE ==="
