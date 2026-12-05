#!/usr/bin/env bash
set -eo pipefail
export SEC3_ROOT="${SEC3_ROOT:-$(pwd)}"
cd "$SEC3_ROOT"
source env.sh

OUT_SM="results/smoke_rebuild"
rm -rf "$OUT_SM"
mkdir -p "$OUT_SM"

echo "=== [1/5] S1 Pilot Smoke (Qwen3-8B + QwQ-32B TP=2) ==="
$PY exp1a_kpm_factorial.py --stage pilot --model qwen3-8b --alt-model qwq-32b --n-sup 24 --n-style 12 --smoke --out "$OUT_SM/exp1a"

echo "=== [2/5] S1 Factorial Smoke (Qwen3-8B on 1 GPU: padded vocab + DynamicCache + QwQ T) ==="
CUDA_VISIBLE_DEVICES=0 $PY exp1a_kpm_factorial.py --stage factorial --model qwen3-8b --n-sup 24 --smoke --out "$OUT_SM/exp1a"

echo "=== [3/5] S1 Validity Smoke (1 GPU vLLM V1 -> HF reload in same process) ==="
CUDA_VISIBLE_DEVICES=0 $PY exp1a_kpm_factorial.py --stage validity --model qwen3-8b --n-sup 24 --smoke --out "$OUT_SM/exp1a"

echo "=== [4/5] S3 MC + Probe/NF/Identity Smoke (GPU0 only) ==="
CUDA_VISIBLE_DEVICES=0 $PY exp3_4_mon_rebuild.py --stage all --model-a qwen3-8b --model-b qwen3-14b --base-model qwen3-8b-base --smoke --out "$OUT_SM/exp34"

echo "=== [5/5] S4/S5 RL + vLLM Colocate + Brier + Sync Check Smoke (GPU0 only) ==="
CUDA_VISIBLE_DEVICES=0 MASTER_PORT=29611 $PY exp7_8_rlvr.py --mode exp8 --model qwen3-8b --arm ctrl_cal_loss --use-vllm --smoke --exp1a-dir "$OUT_SM/exp1a" --out "$OUT_SM/exp78"

echo "ALL_GPU_SMOKE_TESTS_PASSED"
