"""Train / val / test splits.

* train + val come from silver (LLM) labels of the ``pool == "silver"`` conversations;
  split by ``conversation_id`` (StratifiedGroupKFold: groups = conversations, strata = intent), seed 42.
* test = gold (human-checked) rows only.
* A conversation never appears in two splits (checked by ``check_no_leakage``).

Until the gold set exists, ``run_split`` can write ``test_silver_provisional.jsonl`` (LLM labels of the
gold pool) so that the team can debug evaluation code. It is NOT the test set and is never named test.jsonl.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from triage.data.io import data_config, read_jsonl, resolve, write_jsonl


def split_train_val(rows: list[dict], val_size: float = 0.15, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Group split by conversation_id, stratified by intent where possible."""
    from sklearn.model_selection import StratifiedGroupKFold

    if not rows:
        return [], []
    n_splits = max(2, round(1 / val_size))
    groups = np.array([r["conversation_id"] for r in rows])
    y = np.array([r["intent"] for r in rows])
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, val_idx = next(sgkf.split(np.zeros(len(rows)), y, groups))
    val_set = set(val_idx.tolist())
    train = [{**r, "split": "train"} for i, r in enumerate(rows) if i not in val_set]
    val = [{**r, "split": "val"} for i, r in enumerate(rows) if i in val_set]
    return train, val


def check_no_leakage(**splits: list[dict]) -> None:
    """Raise if any conversation_id (or id) is shared between splits."""
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ca = {r["conversation_id"] for r in splits[a]}
            cb = {r["conversation_id"] for r in splits[b]}
            shared = ca & cb
            if shared:
                raise ValueError(f"leakage: {len(shared)} conversations in both {a} and {b}, e.g. {next(iter(shared))}")


def make_splits(silver: list[dict], gold: list[dict] | None, val_size: float = 0.15,
                seed: int = 42) -> dict[str, list[dict]]:
    """Return ``{"train", "val", "test"}`` (``test`` empty if no gold yet).

    Silver rows whose conversation is in gold (the gold pool) are excluded from train/val.
    """
    gold = gold or []
    gold_convs = {r["conversation_id"] for r in gold} | {
        r["conversation_id"] for r in silver if r.get("pool") == "gold"
    }
    pool = [r for r in silver if r["conversation_id"] not in gold_convs]
    train, val = split_train_val(pool, val_size, seed)
    test = [{**r, "split": "test"} for r in gold]
    check_no_leakage(train=train, val=val, test=test)
    return {"train": train, "val": val, "test": test}


def run_split(provisional_test: bool = True) -> dict[str, Path]:
    """CLI hook: write data/processed/{train,val,test}.jsonl."""
    cfg = data_config()
    processed = resolve(cfg["processed_dir"])
    silver = read_jsonl(processed / "silver_labeled.jsonl")
    gold_path = processed / "gold.jsonl"
    gold = read_jsonl(gold_path) if gold_path.exists() else None
    splits = make_splits(silver, gold, cfg["split"]["val_size"], cfg["seed"])
    out: dict[str, Path] = {}
    for name, rows in splits.items():
        if name == "test" and not rows:
            continue
        path = processed / f"{name}.jsonl"
        write_jsonl(rows, path)
        out[name] = path
        print(f"[split] {name}: {len(rows)} rows, {len({r['conversation_id'] for r in rows})} conversations")
    if gold is None:
        print("[split] gold.jsonl not found: test.jsonl NOT written (run `gold-import` after manual annotation)")
        if provisional_test:
            prov = [{**r, "split": "test_provisional"} for r in silver if r.get("pool") == "gold"]
            path = processed / "test_silver_provisional.jsonl"
            write_jsonl(prov, path)
            out["test_silver_provisional"] = path
            print(f"[split] wrote {path.name} ({len(prov)} LLM-labelled gold-pool rows) - for debugging only")
    return out
