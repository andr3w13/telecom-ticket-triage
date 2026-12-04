"""Stratified sampling of client turns for labeling.

Pipeline (``run_sample``):
  1. candidate pool: a random subset of conversations (seed 42) is scanned chunk by chunk;
     every client turn is normalised + PII-masked, classified by ``turn_category`` and pre-labelled;
  2. gold candidates: ``gold_candidates`` turns, ONE per conversation, stratified by pre-label
     (floor per class so that rare classes are present in the test set);
  3. silver: the remaining budget from OTHER conversations, ~2 turns per conversation, stratified
     by pre-label with a floor per class;
  4. a small share of courtesy turns (greetings / thanks) is added on purpose for the ``other`` class;
  5. context (<= ``context_turns`` previous turns, any speaker) is attached and the result is written
     to ``data/processed/unlabeled_sample.jsonl``.

Gold and silver never share a ``conversation_id``, so the gold test set cannot leak into train/val.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from triage.data.io import data_config, list_conversation_ids, load_turns, resolve, write_jsonl
from triage.data.prelabel import prelabel
from triage.data.preprocess import preprocess, turn_category
from triage.utils import set_seed

KEEP_CATEGORIES = ("informative", "courtesy")


# ---------------------------------------------------------------------------
# 1. Candidate pool
# ---------------------------------------------------------------------------
def candidate_table(turns: pd.DataFrame, filter_cfg: dict | None = None) -> pd.DataFrame:
    """Client turns of ordered ``turns`` with clean text, category and pre-labels.

    Columns: conversation_id, turn_idx, text (clean), category, pre_intent, pre_sub_intent,
    pre_label, pre_label_sub_intent, pre_label_source.
    ``pre_label`` = turn-level keyword hit, or (if none) the conversation topic
    (= pre-label of the first informative turn with a keyword hit).
    """
    filter_cfg = filter_cfg or {}
    c = turns.loc[turns["speaker"] == "client", ["conversation_id", "turn_idx", "text"]].copy()
    c["text"] = c["text"].map(preprocess)
    c["category"] = c["text"].map(lambda t: turn_category(t, **filter_cfg))
    hits = c["text"].map(prelabel)
    c["pre_intent"] = hits.map(lambda h: h[0] if h else "unknown")
    c["pre_sub_intent"] = hits.map(lambda h: h[1] if h else "unknown")

    topical = c[(c["category"] == "informative") & (c["pre_intent"] != "unknown")]
    conv_topic = topical.groupby("conversation_id")[["pre_intent", "pre_sub_intent"]].first()
    conv_topic.columns = ["conv_intent", "conv_sub_intent"]
    c = c.join(conv_topic, on="conversation_id")

    own = c["pre_intent"] != "unknown"
    has_conv = c["conv_intent"].notna()
    c["pre_label"] = np.where(own, c["pre_intent"], np.where(has_conv, c["conv_intent"], "unknown"))
    c["pre_label_sub_intent"] = np.where(own, c["pre_sub_intent"], np.where(has_conv, c["conv_sub_intent"], "unknown"))
    c["pre_label_source"] = np.where(own, "turn", np.where(has_conv, "conversation", "none"))
    courtesy = c["category"] == "courtesy"
    c.loc[courtesy, ["pre_label", "pre_label_sub_intent", "pre_label_source"]] = ["other", "thanks", "rule"]
    c = c[c["category"].isin(KEEP_CATEGORIES)]
    return c.drop(columns=["conv_intent", "conv_sub_intent"]).reset_index(drop=True)


def build_candidates(n_conversations: int, seed: int = 42, chunk_size: int = 20000, cache: Path | None = None) -> pd.DataFrame:
    """Scan a random subset of conversations in chunks (bounded memory) and return candidate turns."""
    if cache is not None and cache.exists():
        return pd.read_parquet(cache)
    cfg = data_config()
    ids = list_conversation_ids("main")
    ids = ids.sample(min(n_conversations, len(ids)), random_state=seed).tolist()
    parts = []
    for start in range(0, len(ids), chunk_size):
        chunk = ids[start : start + chunk_size]
        turns = load_turns(set(chunk))
        parts.append(candidate_table(turns, cfg.get("filter")))
        print(f"[sample] scanned {start + len(chunk):,}/{len(ids):,} conversations")
    cand = pd.concat(parts, ignore_index=True)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cand.to_parquet(cache)
    return cand


# ---------------------------------------------------------------------------
# 2-4. Stratified selection
# ---------------------------------------------------------------------------
def allocate(shares: dict[str, float], total: int, floor: int, available: dict[str, int]) -> dict[str, int]:
    """Split ``total`` between classes proportionally to ``shares`` with a per-class ``floor``.

    A class never gets more than ``available``. Classes pinned by the floor or by availability are
    fixed, the rest of the budget is re-distributed proportionally among the others.
    """
    classes = [k for k in shares if available.get(k, 0) > 0]
    fixed: dict[str, int] = {}
    while True:
        free = [k for k in classes if k not in fixed]
        budget = total - sum(fixed.values())
        if not free or budget <= 0:
            break
        norm = sum(shares[k] for k in free) or 1.0
        changed = False
        for k in free:
            q = budget * shares[k] / norm
            if q < floor:
                fixed[k] = min(floor, available[k])
                changed = True
            elif q > available[k]:
                fixed[k] = available[k]
                changed = True
        if not changed:
            break
    out = dict(fixed)
    free = [k for k in classes if k not in fixed]
    budget = total - sum(fixed.values())
    if free and budget > 0:
        norm = sum(shares[k] for k in free) or 1.0
        raw = {k: budget * shares[k] / norm for k in free}
        alloc = {k: int(np.floor(v)) for k, v in raw.items()}
        # distribute the rounding remainder to the largest fractional parts
        rest = budget - sum(alloc.values())
        for k in sorted(free, key=lambda k: raw[k] - alloc[k], reverse=True)[:rest]:
            alloc[k] += 1
        out.update(alloc)
    return {k: int(v) for k, v in out.items() if v > 0}


def _pick_one_per_conversation(pool: pd.DataFrame, quotas: dict[str, int], rng: np.random.Generator,
                               used: set[str]) -> pd.DataFrame:
    """Pick ``quotas[class]`` turns per pre-label class, each from a different, unused conversation.

    Rare classes are processed first so they get their conversations before frequent classes.
    """
    rows = []
    order = sorted(quotas, key=lambda k: (pool["pre_label"] == k).sum())
    for cls in order:
        sub = pool[(pool["pre_label"] == cls) & ~pool["conversation_id"].isin(used)]
        sub = sub.iloc[rng.permutation(len(sub))].drop_duplicates("conversation_id")
        take = sub.head(quotas[cls])
        used.update(take["conversation_id"])
        rows.append(take)
    return pd.concat(rows) if rows else pool.head(0)


def select_sample(cand: pd.DataFrame, cfg: dict, seed: int = 42) -> pd.DataFrame:
    """Select gold candidates and silver turns from the candidate pool (see module docstring)."""
    rng = np.random.default_rng(seed)
    s = cfg["sample"]
    n_total, n_gold = s["n_messages"], s["gold_candidates"]
    n_silver = n_total - n_gold
    n_conv_silver = s["n_conversations"] - n_gold
    other_share = s.get("other_share", 0.06)

    inf = cand[cand["category"] == "informative"]
    courtesy = cand[cand["category"] == "courtesy"]
    shares = inf["pre_label"].value_counts(normalize=True).to_dict()
    used: set[str] = set()

    # --- gold: one turn per conversation
    n_gold_other = round(n_gold * other_share)
    avail = inf.drop_duplicates(["conversation_id", "pre_label"])["pre_label"].value_counts().to_dict()
    q_gold = allocate(shares, n_gold - n_gold_other, s.get("gold_min_per_topic", 20), avail)
    gold = _pick_one_per_conversation(inf, q_gold, rng, used)
    gold_other = _pick_one_per_conversation(courtesy, {"other": n_gold_other}, rng, used)
    gold = pd.concat([gold, gold_other]).assign(pool="gold")

    # --- silver: anchor turns (one per conversation), then extra turns from the same conversations
    n_silver_other = round(n_silver * other_share)
    n_silver_inf = n_silver - n_silver_other
    per_conv = s.get("max_turns_per_conversation", 3)
    floor_conv = int(np.ceil(s.get("min_per_topic", 150) / 2))
    q_anchor = allocate(shares, n_conv_silver, floor_conv, avail)
    anchors = _pick_one_per_conversation(inf, q_anchor, rng, used)
    silver_convs = set(anchors["conversation_id"])

    extra_pool = inf[inf["conversation_id"].isin(silver_convs)].merge(
        anchors[["conversation_id", "turn_idx"]], how="left", on=["conversation_id", "turn_idx"], indicator=True
    )
    extra_pool = extra_pool[extra_pool["_merge"] == "left_only"].drop(columns="_merge")
    extra_pool = extra_pool.iloc[rng.permutation(len(extra_pool))]
    extra_pool["rank"] = extra_pool.groupby("conversation_id").cumcount()
    extra_pool = extra_pool[extra_pool["rank"] < per_conv - 1].sort_values("rank", kind="stable")
    n_extra = max(0, n_silver_inf - len(anchors))
    extra = extra_pool.head(n_extra).drop(columns="rank")

    silver_other_pool = courtesy[courtesy["conversation_id"].isin(silver_convs)]
    silver_other_pool = silver_other_pool.iloc[rng.permutation(len(silver_other_pool))].drop_duplicates("conversation_id")
    silver_other = silver_other_pool.head(n_silver_other)
    silver = pd.concat([anchors, extra, silver_other]).assign(pool="silver")

    out = pd.concat([gold, silver], ignore_index=True)
    return out.sort_values(["pool", "conversation_id", "turn_idx"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 5. Context + export
# ---------------------------------------------------------------------------
def attach_context(sample: pd.DataFrame, context_turns: int = 3, max_chars: int = 400) -> list[dict]:
    """Load the selected conversations again and build contract-style records with context."""
    turns = load_turns(set(sample["conversation_id"]))
    turns["clean"] = turns["text"].map(preprocess)
    by_conv = {cid: g.reset_index(drop=True) for cid, g in turns.groupby("conversation_id", sort=False)}
    records = []
    for r in sample.itertuples(index=False):
        conv = by_conv[r.conversation_id]
        prev = conv[(conv["turn_idx"] < r.turn_idx) & (conv["turn_idx"] >= r.turn_idx - context_turns)]
        context = [
            {"speaker": p.speaker, "text": p.clean if len(p.clean) <= max_chars else p.clean[: max_chars - 3] + "..."}
            for p in prev.itertuples(index=False)
        ]
        records.append(
            {
                "id": f"{r.conversation_id}_{r.turn_idx}",
                "conversation_id": r.conversation_id,
                "turn_idx": int(r.turn_idx),
                "context": context,
                "text": r.text,
                "pre_label": r.pre_label,
                "pre_label_sub_intent": r.pre_label_sub_intent,
                "pre_label_source": r.pre_label_source,
                "turn_category": r.category,
                "pool": r.pool,
            }
        )
    return records


def sample_report(sample: pd.DataFrame) -> pd.DataFrame:
    """Counts per pre-label class and pool (for docs / sanity checks)."""
    return sample.pivot_table(index="pre_label", columns="pool", values="turn_idx", aggfunc="size", fill_value=0)


def run_sample(force: bool = False) -> Path:
    """CLI hook: build the candidate pool, select the sample, write unlabeled_sample.jsonl."""
    cfg = data_config()
    seed = cfg["seed"]
    set_seed(seed)
    cache = resolve(cfg["interim_dir"]) / "candidates.parquet"
    if force and cache.exists():
        cache.unlink()
    cand = build_candidates(cfg["pool"]["n_conversations"], seed=seed, cache=cache)
    sample = select_sample(cand, cfg, seed=seed)
    records = attach_context(sample, cfg["sample"]["context_turns"], cfg["sample"].get("context_max_chars", 400))
    out = resolve(cfg["processed_dir"]) / "unlabeled_sample.jsonl"
    write_jsonl(records, out)
    rep = sample_report(sample)
    print(rep.to_string())
    print(f"[sample] {len(records)} turns from {sample['conversation_id'].nunique()} conversations -> {out}")
    return out


if __name__ == "__main__":
    run_sample()
