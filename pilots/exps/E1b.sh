# E1 rerun at full budget: all GSM8K test + MATH-500, Qwen3 0.6B/1.7B/4B/8B.
set -e
for spec in "qwen3-0.6b 10" "qwen3-1.7b 11" "qwen3-4b 13" "qwen3-8b 14"; do
  set -- $spec
  $PY skip_stage.py gen --model $1 --out $OUT/$1 --budget $2 --n-gsm 1319 --n-math 500 --max-level 5 --reserve-gen 1.5 \
      --skip-N 0 --route-frac 0.5 --min-sent 6 --gen-tokens 2500
  $PY skip_stage.py feat --model $1 --traces-dir $OUT/$1 --out $OUT/$1 --budget 3 --reserve 0.5 \
      --extra-layers 0.25 0.75 --dtr 0 --surprisal 0
done
$PY e1_atlas.py $OUT/atlas.json $OUT/qwen3-0.6b $OUT/qwen3-1.7b $OUT/qwen3-4b $OUT/qwen3-8b
