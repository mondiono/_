"""Run the whole study: splits -> Stage 1-4 fold-run jobs -> Stage 5 (lambda sweep) -> tables, figures, report.

    python scripts/run_all.py --config config/default.yaml               # full: 3 seeds x 5 folds
    python scripts/run_all.py --config config/default.yaml --mode quick  # 1 seed x 2 folds, 20 epochs

Finished fold-runs are skipped, so the command can be re-run after an interruption.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rexgnn.config import load_config  # noqa: E402
from rexgnn.cv import list_jobs, list_sensitivity_jobs, run_jobs, save_splits  # noqa: E402
from rexgnn.report import build_report  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config/default.yaml")
    p.add_argument("--mode", choices=["full", "quick"], default="full")
    p.add_argument("--out", help="override the output directory")
    p.add_argument("--epochs", type=int, help="override the epoch budget (smoke tests)")
    p.add_argument("--datasets", nargs="*", help="only these datasets (e.g. D1)")
    p.add_argument("--encoders", nargs="*", help="only these encoders (e.g. rgat)")
    p.add_argument("--workers", type=int, help="parallel jobs (default from config)")
    p.add_argument("--no-report", action="store_true", help="run jobs only")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, mode=args.mode)
    if args.out:
        cfg["out_dir"] = str(Path(args.out).resolve())
    if args.epochs:
        cfg["model"]["epochs"] = args.epochs
    workers = args.workers or cfg["runtime"]["workers"]
    start = time.time()
    Path(cfg["out_dir"]).mkdir(parents=True, exist_ok=True)
    save_splits(cfg)
    jobs = list_jobs(cfg, args.datasets, args.encoders)
    # slow jobs first so the pool stays busy at the end
    jobs.sort(key=lambda j: (j["encoder"] != "rgat", j["kind"] != "pipeline"))
    run_jobs(jobs, cfg, workers=workers)
    # Stage 5 reads the stored Stage 4 rules, so it runs after the pipeline jobs
    run_jobs(list_sensitivity_jobs(cfg, args.datasets), cfg, workers=workers)
    print(f"jobs finished in {time.time() - start:.0f}s")
    if not args.no_report:
        build_report(cfg)
        print(f"report written to {Path(cfg['out_dir']) / 'report.md'}")


if __name__ == "__main__":
    main()
