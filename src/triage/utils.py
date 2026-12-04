"""Shared helpers: seeding and config loading."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def set_seed(seed: int = 42) -> None:
    """Fix seeds for random, numpy and torch (if installed)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_config(name: str) -> dict[str, Any]:
    """Load configs/<name>.yaml (name may include subdir, e.g. 'models/ner')."""
    path = ROOT / "configs" / f"{name}.yaml"
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
