#!/usr/bin/env bash
set -eo pipefail
export SEC3_ROOT="${SEC3_ROOT:-$(pwd)}"
cd "$SEC3_ROOT"
source env.sh

MODE="${1:-gate}"
MODEL="${2:-qwen3-8b}"
ARM="${3:-std_grpo}"
SEED="${4:-0}"
STEPS="${5:-150}"
EXTRA="${6:-}"

export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-$((29600 + (${SLURM_JOB_ID:-$$} % 1000)))}"
export RANK="${RANK:-0}"
export WORLD_SIZE="${WORLD_SIZE:-1}"
export LOCAL_RANK="${LOCAL_RANK:-0}"

$PY exp7_8_rlvr.py --mode "$MODE" --model "$MODEL" --arm "$ARM" --seed "$SEED" --steps "$STEPS" \
  --exp1a-dir results/exp1a_rebuild --mctrl-npz results/exp1b_256_rebuild/m_ctrl_clean.npz \
  --out results/exp78_rebuild --use-vllm $EXTRA
