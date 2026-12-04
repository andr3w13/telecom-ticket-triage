"""Raw data access: download from HF Hub, CSV -> parquet conversion, conversation loader.

The raw corpus (talkmap/telecom-conversation-corpus) is one big CSV with one row per turn:
``conversation_id, speaker, date_time, text``. We never load the full CSV into pandas:
it is converted once, in streaming mode, into a parquet file in ``data/interim/``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterator

import pandas as pd

from triage.utils import ROOT, load_config

COLUMNS = ["conversation_id", "speaker", "date_time", "text"]


def data_config() -> dict:
    """Return configs/data.yaml as a dict."""
    return load_config("data")


def resolve(path: str | Path) -> Path:
    """Resolve a config path relative to the repo root (absolute paths are kept)."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def raw_dir(cfg: dict | None = None) -> Path:
    """Directory with raw CSV files. Env ``TRIAGE_RAW_DIR`` overrides the config."""
    cfg = cfg or data_config()
    return resolve(os.environ.get("TRIAGE_RAW_DIR") or cfg["raw_dir"])


def raw_path(which: str = "main", cfg: dict | None = None) -> Path:
    """Path of a raw CSV file: ``which`` is a key of ``raw_files`` in data.yaml."""
    cfg = cfg or data_config()
    return raw_dir(cfg) / cfg["raw_files"][which]


def parquet_path(which: str = "main", cfg: dict | None = None) -> Path:
    """Path of the parquet copy of a raw CSV file."""
    cfg = cfg or data_config()
    return resolve(cfg["interim_dir"]) / cfg["parquet"][which]


def download_raw(which: tuple[str, ...] = ("main", "supplemental"), token: str | None = None) -> list[Path]:
    """Download raw CSV files from the HF Hub into ``raw_dir`` (skips files that already exist).

    Works in Colab: the token is taken from the argument or env ``HF_TOKEN``
    (the dataset is public, a token only raises rate limits).
    """
    from huggingface_hub import hf_hub_download  # lazy: not needed for local work

    cfg = data_config()
    out_dir = raw_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for key in which:
        filename = cfg["raw_files"][key]
        target = out_dir / filename
        if not target.exists():
            hf_hub_download(
                repo_id=cfg["dataset"],
                filename=filename,
                repo_type=cfg.get("hf_repo_type", "dataset"),
                local_dir=out_dir,
                token=token or os.environ.get("HF_TOKEN"),
            )
        paths.append(target)
    return paths


def csv_to_parquet(csv_path: Path, out_path: Path, block_size: int = 64 << 20) -> int:
    """Stream a raw CSV into parquet (bounded memory). Adds ``row_idx`` = original row order.

    Returns the number of rows written.
    """
    import pyarrow as pa
    import pyarrow.csv as pacsv
    import pyarrow.parquet as pq

    out_path.parent.mkdir(parents=True, exist_ok=True)
    convert = pacsv.ConvertOptions(column_types={c: pa.string() for c in COLUMNS})
    reader = pacsv.open_csv(
        csv_path,
        read_options=pacsv.ReadOptions(block_size=block_size),
        convert_options=convert,
    )
    writer = None
    n = 0
    try:
        for batch in reader:
            table = pa.Table.from_batches([batch]).select(COLUMNS)
            idx = pa.array(range(n, n + table.num_rows), type=pa.int64())
            table = table.append_column("row_idx", idx)
            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema, compression="zstd")
            writer.write_table(table)
            n += table.num_rows
    finally:
        if writer is not None:
            writer.close()
    return n


def ensure_parquet(which: str = "main", force: bool = False) -> Path:
    """Convert the raw CSV to parquet once (no-op if the parquet already exists)."""
    cfg = data_config()
    out = parquet_path(which, cfg)
    if force or not out.exists():
        src = raw_path(which, cfg)
        if not src.exists():
            raise FileNotFoundError(f"{src} not found: run `python -m triage.cli data --download` first")
        n = csv_to_parquet(src, out)
        print(f"[data] {src.name} -> {out} ({n:,} rows)")
    return out


def list_conversation_ids(which: str = "main") -> pd.Series:
    """All distinct conversation ids, in order of first appearance (reads one column only)."""
    import pyarrow.parquet as pq

    col = pq.read_table(ensure_parquet(which), columns=["conversation_id"]).column(0)
    return pd.Series(col.to_pandas()).drop_duplicates().reset_index(drop=True)


def load_turns(conversation_ids: set[str] | list[str] | None = None, which: str = "main") -> pd.DataFrame:
    """Load turns (optionally only for given conversations) sorted by conversation and time.

    Adds ``turn_idx`` (0-based position inside the conversation) and ``n_turns``.
    """
    import pyarrow.dataset as ds

    dataset = ds.dataset(ensure_parquet(which), format="parquet")
    flt = None
    if conversation_ids is not None:
        flt = ds.field("conversation_id").isin(list(conversation_ids))
    df = dataset.to_table(filter=flt).to_pandas()
    return order_turns(df)


def order_turns(df: pd.DataFrame) -> pd.DataFrame:
    """Sort turns by (conversation_id, date_time, row_idx) and add ``turn_idx`` / ``n_turns``."""
    df = df.copy()
    df["text"] = df["text"].fillna("")
    df["ts"] = pd.to_datetime(df["date_time"], utc=True, format="ISO8601", errors="coerce")
    sort_cols = ["conversation_id", "ts"] + (["row_idx"] if "row_idx" in df.columns else [])
    df = df.sort_values(sort_cols, kind="stable").reset_index(drop=True)
    df["turn_idx"] = df.groupby("conversation_id").cumcount()
    df["n_turns"] = df.groupby("conversation_id")["turn_idx"].transform("size")
    return df


def iter_conversations(df: pd.DataFrame) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield ``(conversation_id, turns)`` from an ordered turns frame."""
    for cid, group in df.groupby("conversation_id", sort=False):
        yield cid, group


def write_jsonl(records: list[dict], path: Path) -> None:
    """Write records as UTF-8 JSON lines (creates parent dirs)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    """Read JSON lines (empty lines are skipped)."""
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_data(download: bool = False, force: bool = False) -> None:
    """CLI hook for ``python -m triage.cli data``: download (optional) and convert to parquet."""
    if download:
        for p in download_raw():
            print(f"[data] raw file: {p}")
    for which in ("main", "supplemental"):
        try:
            ensure_parquet(which, force=force)
        except FileNotFoundError as e:
            print(f"[data] skip {which}: {e}")
