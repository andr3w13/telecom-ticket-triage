"""Проверка файлов моделей по командному манифесту SHA256."""
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(base=ROOT, manifest=None):
    base = Path(base).resolve()
    manifest = Path(manifest) if manifest is not None else base / "model_artifact_manifest.csv"
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Манифест файлов моделей пуст")
    for row in rows:
        relative = Path(row["Path"])
        target = (base / relative).resolve()
        if not target.is_relative_to(base):
            raise ValueError(f"Путь выходит за пределы каталога P2: {relative}")
        if not target.is_file():
            raise FileNotFoundError(target)
        if target.stat().st_size != int(row["Size_bytes"]):
            raise ValueError(f"Размер файла не совпадает с манифестом: {relative}")
        if digest(target).lower() != row["SHA256"].strip().lower():
            raise ValueError(f"Контрольная сумма SHA256 не совпадает: {relative}")
    return len(rows)


if __name__ == "__main__":
    print(f"Проверено файлов моделей: {verify()}")
