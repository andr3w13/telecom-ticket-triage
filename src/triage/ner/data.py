"""Small I/O helpers shared by the P3 modules (NER, attributes).

- reading ``data/processed/{split}.jsonl`` (contract "Размеченный пример");
- writing ``reports/metrics/<task>_<model>.json`` in the common format.

Kept dependency-free on purpose; can be moved to ``triage.utils`` later.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from triage.utils import ROOT


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the repository root (absolute paths kept)."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def read_jsonl(path: str | Path) -> list[dict]:
    """Read a JSONL file into a list of dicts (empty lines skipped)."""
    with resolve_path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_split(data_dir: str | Path, split: str) -> list[dict]:
    """Load ``<data_dir>/<split>.jsonl``."""
    path = resolve_path(data_dir) / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Labeled data is produced by P1 (`python -m triage.cli split`)."
        )
    return read_jsonl(path)


def git_commit() -> str | None:
    """Current git commit hash, or None outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_metrics(
    path: str | Path,
    task: str,
    model: str,
    config: dict,
    split: str,
    metrics: dict,
    seed: int = 42,
    extra: dict | None = None,
) -> Path:
    """Write metrics in the team format: task, model, config, seed, git_commit, split, metrics."""
    payload: dict[str, Any] = {
        "task": task,
        "model": model,
        "config": config,
        "seed": seed,
        "git_commit": git_commit(),
        "split": split,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": metrics,
    }
    if extra:
        payload.update(extra)
    out = resolve_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
