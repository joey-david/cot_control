# E3 rerun with forced-answer skips (delete k sentences before the answer first appears, then force \boxed{),
# plus the free-continuation skips, on all GSM8K test + MATH-500 (all levels). Qwen3-1.7B.
set -e
$PY skip_stage.py gen --model qwen3-1.7b --out $OUT --budget 40 --n-gsm 1319 --n-math 500 --max-level 5 --reserve-gen 20 \
    --max-spans 1200 --skip-N 4 --forced 1
$PY skip_stage.py feat --model qwen3-1.7b --traces-dir $OUT --out $OUT --budget 14 --spans spans_forced.jsonl --features features_forced.jsonl
$PY analyze_skip.py $OUT/features_forced.jsonl $OUT/report_forced.json
