#!/bin/bash
# Full-length stabilized networks at L = 22 (zero-mean output + input noise 0.03, chosen on
# the validation rollout in a 30k-step sweep; see README finding 7). Waits for the GPU part
# of queue_l22.sh (the protocol-faithful networks) to finish first.
#   bash experiments/dynabench/queue_l22_stab.sh 2>&1 | tee logs/queue_l22_stab.log
set -u
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/../.."
until grep -q "galerkin.py" logs/queue_l22.log 2>/dev/null; do sleep 60; done

run() {
  echo "=== $(date '+%F %T') $*"
  "$@" || echo "FAILED ($?): $*"
}
for model in resnet cnn; do
  for H in 8 1; do
    run uv run --frozen python experiments/dynabench/train_ml.py --model $model --L 22 --H $H \
      --zero-mean --noise 0.03 --tag stab
  done
done
echo "QUEUE DONE"
