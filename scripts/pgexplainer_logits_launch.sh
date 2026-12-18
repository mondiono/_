#!/bin/sh
# Runs scripts/pgexplainer_logits.py for all 15 fold-runs, N at a time (default 5); finished fold-runs are skipped.
cd "$(dirname "$0")/.." || exit 1
N=${1:-5}
LOG=outputs/baselines/pgexplainer_logits/logs; mkdir -p "$LOG"
for s in 0 1 2; do for f in 1 2 3 4 5; do echo "${s}_${f}"; done; done |
  xargs -P "$N" -I{} sh -c "python scripts/pgexplainer_logits.py --jobs {} > $LOG/run_{}.log 2>&1"
