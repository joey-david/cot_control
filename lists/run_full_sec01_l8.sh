#!/usr/bin/env bash
set -eo pipefail
$PY sections/01_localization_and_repair/exp_opreg_repaired.py --model llama3.1-8b --out results/sec01_repaired
