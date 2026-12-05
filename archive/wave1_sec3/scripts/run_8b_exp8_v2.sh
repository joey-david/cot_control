#!/usr/bin/env bash
set -eo pipefail
FJ=results/qwen3-8b_exp34/foreign_llama3.1-8b.jsonl
( export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16; $PY exp8_meta_rl.py --model qwen3-8b --lora --arm std_grpo --foreign-jsonl "$FJ" --out results/qwen3-8b_exp8_v2 --steps 40 --eval-every 10 --P 8 --G 4 --max-new 768 --eval-max-new 1408 ) > logs/s3_exp8_v2-${SLURM_JOB_ID}-g0.out 2>&1 &
( export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=16; $PY exp8_meta_rl.py --model qwen3-8b --lora --arm meta_rl --foreign-jsonl "$FJ" --out results/qwen3-8b_exp8_v2 --steps 40 --eval-every 10 --P 8 --G 4 --max-new 768 --eval-max-new 1408 ) > logs/s3_exp8_v2-${SLURM_JOB_ID}-g1.out 2>&1 &
wait
