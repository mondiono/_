"""Configuration loading and quick/full mode handling."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None, mode: str = "full") -> dict:
    """Read the YAML config and apply the run mode.

    The returned dict gets four derived keys: ``mode``, ``run_seeds``,
    ``run_folds`` and ``out_dir`` (absolute). In quick mode the epoch budget
    is also reduced; nothing else changes, so quick runs use the same splits.
    """
    if path is None:
        path = PROJECT_ROOT / "config" / "default.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    if mode == "quick":
        cfg["run_seeds"] = list(cfg["quick"]["seeds"])
        cfg["run_folds"] = list(cfg["quick"]["folds"])
        cfg["model"]["epochs"] = int(cfg["quick"]["epochs"])
        cfg["out_dir"] = str(resolve(cfg["quick_outputs_dir"]))
    elif mode == "full":
        cfg["run_seeds"] = list(cfg["seeds"])
        cfg["run_folds"] = list(cfg["full"]["folds"])
        cfg["out_dir"] = str(resolve(cfg["outputs_dir"]))
    else:
        raise ValueError(f"unknown mode {mode!r}")
    cfg["mode"] = mode
    return cfg


def resolve(path: str | Path) -> Path:
    """Resolve a config path relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()
