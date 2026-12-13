#!/usr/bin/env bash
# Second pass: symmetry-sparse SINDy at higher rank, and n_train = 1000 (run after
# queue_sparse.sh, from the repo root, inside tmux):
#   bash experiments/dynabench/queue_sparse2.sh 2>&1 | tee logs/queue_sparse2.log
set -u
export PYTHONUNBUFFERED=1
PY="uv run --frozen python experiments/dynabench"

run() { echo "=== $(date '+%F %T') $*"; "$@" || echo "!!! FAILED ($?): $*"; }

G="--grid masked_stlsq=0.01,0.03,0.1"
run $PY/run_sparse.py --basis fourier --n-train 100 --ranks 148 196 252 --block $G --test
run $PY/run_sparse.py --basis fourier --n-train 1000 --ranks 108 \
    --methods dense stlsq masked masked_stlsq --grid stlsq=0.01,0.03 masked_stlsq=0.01,0.03,0.1 --test
run $PY/run_sparse.py --basis fourier --n-train 1000 --ranks 148 196 252 --block $G --test
echo "=== $(date '+%F %T') queue done"
