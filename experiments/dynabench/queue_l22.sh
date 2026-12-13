#!/usr/bin/env bash
# First full pass at L = 22 (run from the repo root, inside tmux):
#   bash experiments/dynabench/queue_l22.sh 2>&1 | tee logs/queue_l22.log
# Networks first (GPU), then the CPU-bound reduced-order arms. Each line writes
# results/<name>.json; a failure is logged and the queue moves on.
set -u
export PYTHONUNBUFFERED=1
PY="uv run --frozen python experiments/dynabench"

run() { echo "=== $(date '+%F %T') $*"; "$@" || echo "!!! FAILED ($?): $*"; }

run $PY/evaluate.py --L 22
for model in cnn resnet; do
  for H in 8 1; do
    run $PY/train_ml.py --model "$model" --L 22 --H "$H"
  done
done
run $PY/galerkin.py --L 22 --n-train 1000 --ranks 33 67 110
run $PY/run_sindy.py --L 22 --n-train 100
run $PY/run_sindy.py --L 22 --n-train 100 --discrete
echo "=== $(date '+%F %T') queue done"
