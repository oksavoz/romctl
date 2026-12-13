#!/usr/bin/env bash
# Rest of queue_sparse.sh after the Fourier scan, without the POD absolute-threshold STLSQ
# scan (run_sindy.py already has it at ranks 34/68/110), bagging only up to rank 68, and
# the trapping study run separately:
#   bash experiments/dynabench/queue_sparse_b.sh 2>&1 | tee -a logs/queue_sparse.log
set -u
export PYTHONUNBUFFERED=1
PY="uv run --frozen python experiments/dynabench"

run() { echo "=== $(date '+%F %T') $*"; "$@" || echo "!!! FAILED ($?): $*"; }

run $PY/run_sparse.py --basis pod --n-train 100 --ranks 36 68 \
    --methods dense stlsq_rel sr3_l0 sr3_l1 ens_sr3 --test
run $PY/run_sparse.py --basis pod --n-train 100 --ranks 108 \
    --methods dense stlsq_rel sr3_l0 sr3_l1 --test
echo "=== $(date '+%F %T') queue done"
