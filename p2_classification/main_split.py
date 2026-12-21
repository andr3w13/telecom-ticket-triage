"""Фиксированное разбиение из main, коммит f62a45f."""

import hashlib
import json
from pathlib import Path


ID_DIGESTS = {
    "train": "cfd01a29a94b1591f79763ff76f9d59f026dfacb05dc8ca726a8d2830921fe73",
    "val": "256638c97bdbd67985a2409427afec4ef328d3274ad1f4169be908f97621bbb4",
    "test": "312612de800994892c0ce1ff01c4dbc02f44ddfd58a9094b7cb79ebc7ffa106f"
}


def read_split(root, name):
    """Проверяет идентификаторы и назначение каждой записи."""
    path = Path(root) / "data" / "processed" / f"{name}.jsonl"
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    ids = sorted(row["id"] for row in rows)
    digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    if digest != ID_DIGESTS[name] or any(r["split"] != name for r in rows):
        raise ValueError(f"Изменилось разбиение {name}. Проверьте файл {path.name}.")
    return rows


def load_splits(root, silver):
    """Проверяет состав Silver и отсутствие общих диалогов с test."""
    train, val, test = (read_split(root, name) for name in ("train", "val", "test"))
    original = {row["id"]: row for row in silver}
    if set(original) != {r["id"] for r in train + val}:
        raise ValueError("Состав Silver отличается от выборки main.")
    fields = ("text", "context", "conversation_id", "intent", "sub_intent", "sentiment", "urgency", "entities")
    for row in train + val:
        if any(row[key] != original[row["id"]][key] for key in fields):
            raise ValueError(f"Разметка Silver изменилась для {row['id']}.")
    seen = set()
    for part in (train, val, test):
        dialogs = {row["conversation_id"] for row in part}
        if seen & dialogs:
            raise ValueError("Между выборками есть общие диалоги.")
        seen.update(dialogs)
    return train, val, test
