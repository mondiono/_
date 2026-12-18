#!/bin/sh
# Runs scripts/pgexplainer_fidelity.py for all 15 fold-runs, N at a time (default 5), one process per fold-run.
# Usage: sh scripts/pgexplainer_launch.sh [N] [subgraph|full]     (finished fold-runs are skipped)
cd "$(dirname "$0")/.." || exit 1
N=${1:-5}; EMB=${2:-subgraph}
LOG=outputs/baselines/pgexplainer/logs; mkdir -p "$LOG"
for s in 0 1 2; do for f in 1 2 3 4 5; do echo "${s}_${f}"; done; done |
  xargs -P "$N" -I{} sh -c "python scripts/pgexplainer_fidelity.py --jobs {} --embeddings $EMB > $LOG/run_${EMB}_{}.log 2>&1"
