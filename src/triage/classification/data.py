"""Loading labeled examples and turning them into (input text, label) pairs.

Expected data (contract "Размеченный пример", CLAUDE.md section 6):
``data/processed/{train,val,test}.jsonl``. For tests and smoke runs a single
JSONL file with a ``split`` field can be used instead (config key ``data_path``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from triage.classification.features import build_input
from triage.utils import ROOT

SPLITS = ("train", "val", "test")
FLAT_SEPARATOR = "/"


def resolve_path(path: str | Path) -> Path:
    """Absolute paths are kept, relative ones are resolved from the repo root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_splits(cfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Return ``{"train": [...], "val": [...], "test": [...]}``.

    Uses ``cfg["data_path"]`` (one file with a ``split`` field) if given,
    otherwise ``cfg["data_dir"]/{split}.jsonl``. Missing split files give
    empty lists (e.g. gold test is not ready yet).
    """
    if cfg.get("data_path"):
        records = read_jsonl(resolve_path(cfg["data_path"]))
        return {s: [r for r in records if r.get("split") == s] for s in SPLITS}

    data_dir = resolve_path(cfg.get("data_dir", "data/processed"))
    splits = {}
    for s in SPLITS:
        path = data_dir / f"{s}.jsonl"
        splits[s] = read_jsonl(path) if path.exists() else []
    if not splits["train"]:
        raise FileNotFoundError(
            f"No training data in {data_dir}/train.jsonl. "
            "Data is prepared by P1 (python -m triage.cli split)."
        )
    return splits


def get_label(record: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    """Target label of a record.

    ``label_field`` names the field (intent, sub_intent, sentiment, urgency).
    If ``label_prefix_field`` is set (e.g. ``intent`` for sub-intent), the label
    is flat: ``"<prefix>/<label>"``, e.g. ``"mobile_data/slow_speed"``.
    """
    value = record.get(cfg["label_field"])
    if value in (None, ""):
        return None
    prefix_field = cfg.get("label_prefix_field")
    if prefix_field:
        prefix = record.get(prefix_field)
        if prefix in (None, ""):
            return None
        return f"{prefix}{FLAT_SEPARATOR}{value}"
    return str(value)


def record_to_input(record: dict[str, Any], cfg: dict[str, Any]) -> str:
    return build_input(
        record.get("text", ""),
        record.get("context") or [],
        use_context=bool(cfg.get("use_context", True)),
        max_context_turns=int(cfg.get("max_context_turns", 3)),
    )


def prepare(records: list[dict[str, Any]], cfg: dict[str, Any]) -> tuple[list[dict], list[str], list[str]]:
    """Filter records without a label; return (records, input texts, labels)."""
    kept, texts, labels = [], [], []
    for r in records:
        label = get_label(r, cfg)
        if label is None:
            continue
        kept.append(r)
        texts.append(record_to_input(r, cfg))
        labels.append(label)
    return kept, texts, labels
