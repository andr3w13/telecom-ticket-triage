from pathlib import Path
import random

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent


def load_config(name):
    """Читает параметры модуля."""
    return yaml.safe_load((ROOT / f"{name}.yaml").read_text(encoding="utf-8"))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
