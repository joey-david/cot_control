# E5 rerun at full budget: more problems (all GSM8K test + MATH-500 <= level 3) and forced-answer skips.
set -e
$PY skip_stage.py gen --model qwen3-1.7b --out $OUT/self --budget 12 --n-gsm 1319 --n-math 500 --reserve-gen 1 --skip-N 0
$PY skip_stage.py gen --model r1-qwen-1.5b --out $OUT/foreign --budget 12 --n-gsm 1319 --n-math 500 --reserve-gen 1 --skip-N 0 --min-sent 5
$PY e5_foreign.py build $OUT/self $OUT/foreign $OUT/prepared.jsonl
$PY skip_stage.py gen --model qwen3-1.7b --out $OUT --traces-from $OUT/prepared.jsonl --budget 18 --ks 1 2 4 \
    --per-trace 3 --min-sent 5 --max-spans 3000 --skip-N 4 --forced 1
$PY skip_stage.py feat --model qwen3-1.7b --traces-dir $OUT --out $OUT --budget 6 --dtr 0
$PY skip_stage.py feat --model qwen3-1.7b --traces-dir $OUT --out $OUT --budget 6 --dtr 0 \
    --spans spans_forced.jsonl --features features_forced.jsonl
$PY e5_foreign.py analyze $OUT features.jsonl report_free.json
$PY e5_foreign.py analyze $OUT features_forced.jsonl report_forced.json
