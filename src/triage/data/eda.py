"""Lightweight EDA: corpus-wide aggregates + statistics on a random sample of conversations.

Outputs (tables, small, committed): ``reports/figures/eda_*.csv`` and ``reports/figures/eda_summary.json``.
Plots are drawn from these tables in ``notebooks/00_p1_eda.ipynb`` (matplotlib is not a project
dependency, so the notebook runs in Colab or any env with matplotlib).

Run: ``python -m triage.cli eda`` (hook ``run_eda``) or ``python -m triage.data.eda``.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from triage.data.io import data_config, ensure_parquet, list_conversation_ids, load_turns
from triage.data.prelabel import prelabel
from triage.data.preprocess import normalize_text, preprocess, turn_category
from triage.utils import ROOT

FIG_DIR = ROOT / "reports" / "figures"

_STOP = set(
    "i i'm im me my the a an and or to of in on for with is it it's that this be have has was are you your "
    "can could would will just so but not no yes yeah okay ok sure please thanks thank hi hello um uh "
    "about if do don't what how there they them we our at from as been get got some any all".split()
)
_TOKEN_RX = re.compile(r"[a-z][a-z'\-]+")


def corpus_aggregates(which: str = "main") -> dict:
    """Cheap whole-file aggregates (reads only small columns + text lengths row group by row group)."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    path = ensure_parquet(which)
    meta = pq.read_table(path, columns=["conversation_id", "speaker"]).to_pandas()
    per_conv = meta.groupby("conversation_id").size()
    first_speaker = meta.groupby("conversation_id")["speaker"].first().value_counts(normalize=True)

    pf = pq.ParquetFile(path)
    lens: dict[str, list[np.ndarray]] = {"agent": [], "client": []}
    empty = 0
    for i in range(pf.num_row_groups):
        rg = pf.read_row_group(i, columns=["speaker", "text"])
        ln = pc.utf8_length(pc.fill_null(rg.column("text"), "")).to_numpy(zero_copy_only=False)
        sp = rg.column("speaker").to_numpy(zero_copy_only=False)
        empty += int((ln == 0).sum())
        for s in lens:
            lens[s].append(ln[sp == s])
    len_stats = {}
    for s, parts in lens.items():
        arr = np.concatenate(parts)
        len_stats[s] = {
            "n": int(arr.size),
            "mean_chars": round(float(arr.mean()), 1),
            "median_chars": float(np.median(arr)),
            "p95_chars": float(np.percentile(arr, 95)),
            "max_chars": int(arr.max()),
        }
    return {
        "file": path.name,
        "n_rows": int(len(meta)),
        "n_conversations": int(per_conv.size),
        "speaker_share": meta["speaker"].value_counts(normalize=True).round(4).to_dict(),
        "turns_per_conversation": {
            k: float(v) for k, v in per_conv.describe(percentiles=[0.05, 0.5, 0.95, 0.99]).round(2).items()
        },
        "first_speaker_share": first_speaker.round(4).to_dict(),
        "empty_texts": empty,
        "text_length": len_stats,
    }


def top_ngrams(texts: pd.Series, n: int = 2, k: int = 40) -> pd.DataFrame:
    """Most frequent word n-grams (stop-word-only n-grams are skipped)."""
    cnt: Counter = Counter()
    for t in texts:
        toks = _TOKEN_RX.findall(t.lower())
        for i in range(len(toks) - n + 1):
            gram = toks[i : i + n]
            if all(w in _STOP for w in gram):
                continue
            cnt[" ".join(gram)] += 1
    return pd.DataFrame(cnt.most_common(k), columns=["ngram", "count"])


def client_turn_table(turns: pd.DataFrame) -> pd.DataFrame:
    """Client turns with clean text, category and keyword pre-label."""
    c = turns[turns["speaker"] == "client"].copy()
    c["clean"] = c["text"].map(preprocess)
    c["category"] = c["clean"].map(turn_category)
    hits = c["clean"].map(prelabel)
    c["pre_intent"] = hits.map(lambda h: h[0] if h else "unknown")
    c["pre_sub_intent"] = hits.map(lambda h: h[1] if h else "unknown")
    return c


def sample_stats(turns: pd.DataFrame, out_dir: Path = FIG_DIR) -> dict:
    """Statistics on a sample of whole conversations; writes eda_*.csv tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    turns = turns.copy()
    turns["n_chars"] = turns["text"].str.len()
    turns["n_words"] = turns["text"].str.split().str.len()

    # Lengths and turns per conversation
    turns.groupby("speaker")[["n_chars", "n_words"]].describe(percentiles=[0.05, 0.5, 0.95]).round(1).T.to_csv(
        out_dir / "eda_lengths_by_speaker.csv"
    )
    per_conv = turns.groupby("conversation_id").agg(
        n_turns=("turn_idx", "size"), n_client=("speaker", lambda s: int((s == "client").sum()))
    )
    per_conv["n_turns"].value_counts().sort_index().rename("n_conversations").to_csv(out_dir / "eda_turns_per_conversation.csv")
    turns.loc[turns.speaker == "client", "n_words"].clip(upper=80).value_counts().sort_index().rename("n_turns").to_csv(
        out_dir / "eda_client_words_hist.csv"
    )

    c = client_turn_table(turns)
    cat = c["category"].value_counts()
    pd.DataFrame({"count": cat, "share": (cat / cat.sum()).round(4)}).to_csv(out_dir / "eda_turn_categories.csv")

    # Duplicates / templates
    norm = c["clean"].str.lower()  # PII-masked: the committed table contains no PINs / numbers
    dup = norm.value_counts()
    dup.head(50).rename("count").to_csv(out_dir / "eda_top_duplicate_client_turns.csv")

    # Topics: pre-label of the first informative turn per conversation and of all informative turns
    inf = c[c["category"] == "informative"]
    first = inf.groupby("conversation_id").head(1)
    topics = pd.DataFrame(
        {
            "first_turn_share": first["pre_intent"].value_counts(normalize=True),
            "all_informative_share": inf["pre_intent"].value_counts(normalize=True),
        }
    ).fillna(0).round(4).sort_values("first_turn_share", ascending=False)
    topics.to_csv(out_dir / "eda_prelabel_intents.csv")
    inf.groupby(["pre_intent", "pre_sub_intent"]).size().rename("n_turns").sort_values(ascending=False).to_csv(
        out_dir / "eda_prelabel_sub_intents.csv"
    )

    # N-grams of client turns
    top_ngrams(inf["clean"], 2).to_csv(out_dir / "eda_client_bigrams.csv", index=False)
    top_ngrams(inf["clean"], 3).to_csv(out_dir / "eda_client_trigrams.csv", index=False)

    # Text quality indicators (client turns)
    raw = c["text"]
    quality = {
        "client_turns": int(len(c)),
        "empty": int((raw.str.strip() == "").sum()),
        "unique_share_after_masking": round(float(dup.size / len(c)), 4),
        "pii_masked_share": round(float((c["clean"] != raw.map(normalize_text)).mean()), 4),
        "stage_directions_share": round(float(raw.str.contains(r"\([a-z ]+\)|\*[a-z ]+\*", regex=True).mean()), 4),
        "placeholder_share": round(float(raw.str.contains(r"\[insert|\[[A-Z][a-z]+ [A-Z]", regex=True).mean()), 4),
        "no_final_punctuation_share": round(1.0 - float(raw.str.strip().str.contains(r"[.!?)\"*]$", regex=True).astype(bool).mean()), 4),
        "informative_turns_per_conversation_mean": round(float(inf.groupby("conversation_id").size().mean()), 2),
        "conversations_with_informative_turn_share": round(float(inf["conversation_id"].nunique() / per_conv.shape[0]), 4),
    }
    return {
        "n_conversations": int(per_conv.shape[0]),
        "n_turns": int(len(turns)),
        "turns_per_conversation_mean": round(float(per_conv["n_turns"].mean()), 2),
        "client_share": round(float((turns.speaker == "client").mean()), 4),
        "turn_categories": (cat / cat.sum()).round(4).to_dict(),
        "quality": quality,
        "topics_first_turn": topics["first_turn_share"].to_dict(),
    }


def run_eda(n_conversations: int = 20000, seed: int | None = None) -> dict:
    """CLI hook: full-file aggregates + sample statistics -> reports/figures/eda_*."""
    cfg = data_config()
    seed = cfg["seed"] if seed is None else seed
    summary: dict = {"corpus": corpus_aggregates("main")}
    try:
        summary["supplemental"] = corpus_aggregates("supplemental")
    except FileNotFoundError:
        pass
    ids = list_conversation_ids("main").sample(n_conversations, random_state=seed)
    turns = load_turns(set(ids))
    summary["sample"] = sample_stats(turns)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    (FIG_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False)[:3000])
    return summary


def print_dialogs(n: int = 20, seed: int = 0, max_chars: int = 200, which: str = "main") -> None:
    """Print random dialogs compactly (for the manual reading part of the EDA)."""
    ids = list_conversation_ids(which).sample(n, random_state=seed)
    turns = load_turns(set(ids), which=which)
    for cid, g in turns.groupby("conversation_id", sort=False):
        print(f"=== {cid}")
        for _, r in g.iterrows():
            print(f"  [{r.turn_idx:02d}] {r.speaker[:1].upper()}: {preprocess(r.text)[:max_chars]}")


if __name__ == "__main__":
    run_eda()
