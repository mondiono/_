"""Shared fixtures. Tests read stored full-mode results from outputs/ where they need them."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rexgnn.config import load_config, resolve  # noqa: E402
from rexgnn.data import load_graph  # noqa: E402
from rexgnn.train import setup_determinism  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    setup_determinism(1)
    return load_config(ROOT / "config" / "default.yaml", mode="full")


@pytest.fixture(scope="session")
def d1(cfg):
    return load_graph("D1", str(resolve(cfg["datasets"]["D1"]["path"])))


@pytest.fixture(scope="session")
def pe_typed(cfg):
    """PE Malware, typed graph (dataset PE of config/pe_malware.yaml)."""
    return load_graph("PE", str(ROOT / "data" / "dataset_2_1000_typed_kg.pt"))
