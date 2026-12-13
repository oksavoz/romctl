#!/usr/bin/env bash
# Sparsity / optimizer / stability study for POD + SINDy at L = 22 (run from the repo root,
# inside tmux):  bash experiments/dynabench/queue_sparse.sh 2>&1 | tee logs/queue_sparse.log
set -u
export PYTHONUNBUFFERED=1
PY="uv run --frozen python experiments/dynabench"

run() { echo "=== $(date '+%F %T') $*"; "$@" || echo "!!! FAILED ($?): $*"; }

run $PY/run_sparse.py --basis fourier --n-train 100 --ranks 36 68 108 --test
run $PY/run_sparse.py --basis pod --n-train 100 --ranks 36 68 108 --test
run $PY/run_trapping.py --n-train 100
echo "=== $(date '+%F %T') queue done"
