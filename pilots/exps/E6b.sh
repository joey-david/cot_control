# E6 rerun: full budget, forced-answer + free skips; no surprisal for 8B (cached Qwen3-8B-Base shard is truncated).
set -e
for spec in "qwen3-0.6b 9 2" "qwen3-1.7b 9 2" "qwen3-4b 10 3" "qwen3-8b 11 3" "llama3.1-8b 9 3"; do
  set -- $spec
  ms=10; [[ $1 == llama* ]] && ms=6
  sur=1; [[ $1 == qwen3-8b ]] && sur=0
  $PY skip_stage.py gen --model $1 --out $OUT/$1 --budget $2 --n-gsm 400 --n-math 150 --reserve-gen $(( $2 / 2 )) \
      --max-spans 360 --skip-N 3 --cont-tokens 1024 --min-sent $ms --gen-tokens 2500 --forced 1
  $PY skip_stage.py feat --model $1 --traces-dir $OUT/$1 --out $OUT/$1 --budget $3 --reserve 0.3 --surprisal $sur --dtr 0
  $PY skip_stage.py feat --model $1 --traces-dir $OUT/$1 --out $OUT/$1 --budget $3 --reserve 0.3 --surprisal $sur --dtr 0 \
      --spans spans_forced.jsonl --features features_forced.jsonl || true
done
M="$OUT/qwen3-0.6b $OUT/qwen3-1.7b $OUT/qwen3-4b $OUT/qwen3-8b $OUT/llama3.1-8b"
$PY e6_collapse.py $OUT/collapse_free.json $M
FEAT=features_forced.jsonl $PY e6_collapse.py $OUT/collapse_forced.json $M
