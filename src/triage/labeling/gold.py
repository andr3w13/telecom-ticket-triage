"""Gold set: annotation sheets for the team, import of filled sheets, Cohen's kappa, LLM-vs-gold agreement.

Design (defaults from configs/data.yaml -> annotation):
  * gold items = the ``pool == "gold"`` rows of silver_labeled.jsonl (600 turns, one per conversation);
  * 5 annotators -> 10 pairs; each pair double-labels ``overlap_per_pair`` (15) items -> 150 overlap items;
  * the remaining 450 items are split evenly (90 per person) -> 150 rows per person;
  * sheets are pre-filled with the LLM labels (annotators correct them, as agreed in CLAUDE.md).
    Pre-filling anchors people on the LLM answer, so kappa is an optimistic estimate - see docs.

Files:
  data/annotation/batch_<k>.csv            sheet for annotator k (UTF-8 with BOM, opens in Excel / Google Sheets)
  data/annotation/disagreements.csv        overlap rows where the two annotators disagree (for the team lead)
  data/annotation/adjudication.csv         optional, filled by the team lead: id + final labels
  data/processed/gold.jsonl                final gold rows (label_source = "human", split = "test")
  reports/metrics/labeling_agreement.json  kappa between annotators + LLM-vs-gold agreement
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from triage.data.io import read_jsonl, write_jsonl
from triage.labeling.parse import entities_to_spans, merge_sub_intent
from triage.utils import ROOT, load_config

LABEL_FIELDS = ["intent", "sub_intent", "sentiment", "urgency"]
SHEET_COLUMNS = [
    "row", "id", "pair", "context", "text",
    "intent", "sub_intent", "sentiment", "urgency", "entities", "comment", "done",
    "llm_intent", "llm_sub_intent", "llm_sentiment", "llm_urgency", "llm_entities",
]


# ---------------------------------------------------------------------------
# Entities <-> sheet cell
# ---------------------------------------------------------------------------
def entities_to_cell(entities: list[dict]) -> str:
    """``[{"label": "DEVICE", "text": "iPhone 12"}, ...]`` -> ``"DEVICE: iPhone 12 | ..."``."""
    return " | ".join(f"{e['label']}: {e['text']}" for e in entities)


def cell_to_entities(cell: str, allowed: set[str]) -> tuple[list[dict], list[str]]:
    """Parse ``"LABEL: text | LABEL: text"``; returns ``(entities, errors)``."""
    ents, errors = [], []
    if not isinstance(cell, str) or not cell.strip():
        return ents, errors
    for part in cell.split("|"):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            errors.append(f"bad entity '{part}' (expected LABEL: text)")
            continue
        label, text = part.split(":", 1)
        label, text = label.strip().upper(), text.strip()
        if label not in allowed:
            errors.append(f"unknown entity label '{label}'")
        elif text:
            ents.append({"label": label, "text": text})
    return ents, errors


def render_context(context: list[dict]) -> str:
    return "\n".join(f"{t['speaker']}: {t['text']}" for t in context)


# ---------------------------------------------------------------------------
# Export sheets
# ---------------------------------------------------------------------------
def assign_annotators(ids: list[str], n_annotators: int = 5, overlap_per_pair: int = 15,
                      seed: int = 42) -> list[tuple[str, int, str]]:
    """Return ``(id, annotator, pair)`` assignments; overlap items appear twice (once per annotator of the pair)."""
    rng = np.random.default_rng(seed)
    ids = list(ids)
    rng.shuffle(ids)
    pairs = list(itertools.combinations(range(1, n_annotators + 1), 2))
    n_overlap = min(len(pairs) * overlap_per_pair, len(ids))
    out: list[tuple[str, int, str]] = []
    for i, item in enumerate(ids[:n_overlap]):
        a, b = pairs[i % len(pairs)]
        out += [(item, a, f"{a}-{b}"), (item, b, f"{a}-{b}")]
    for i, item in enumerate(ids[n_overlap:]):
        out.append((item, i % n_annotators + 1, ""))
    return out


def make_annotation_batches(rows: list[dict], out_dir: Path, n_annotators: int = 5, overlap_per_pair: int = 15,
                            seed: int = 42, blind_overlap: bool = True) -> list[Path]:
    """Write ``batch_<k>.csv`` sheets. ``rows`` are silver rows of the gold pool (with LLM labels).

    ``blind_overlap=True`` (default) leaves overlap rows without any LLM labels, both in the editable
    columns and in the ``llm_*`` reference columns (honest kappa, more work); other rows are pre-filled.
    """
    by_id = {r["id"]: r for r in rows}
    assign = assign_annotators(list(by_id), n_annotators, overlap_per_pair, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    rng = np.random.default_rng(seed)
    for k in range(1, n_annotators + 1):
        mine = [(i, p) for i, a, p in assign if a == k]
        order = rng.permutation(len(mine))
        recs = []
        for row_no, j in enumerate(order, start=1):
            item_id, pair = mine[j]
            r = by_id[item_id]
            llm = {f: r.get(f, "") for f in LABEL_FIELDS}
            llm_ents = entities_to_cell(r.get("entities", []))
            prefill = not (blind_overlap and pair)
            recs.append({
                "row": row_no, "id": item_id, "pair": pair, "context": render_context(r.get("context", [])),
                "text": r["text"],
                **{f: (llm[f] if prefill else "") for f in LABEL_FIELDS},
                "entities": llm_ents if prefill else "", "comment": "", "done": "",
                # blind rows hide the LLM reference columns too, otherwise the annotator still sees the answer
                **{f"llm_{f}": (llm[f] if prefill else "") for f in LABEL_FIELDS},
                "llm_entities": llm_ents if prefill else "",
            })
        path = out_dir / f"batch_{k}.csv"
        pd.DataFrame(recs, columns=SHEET_COLUMNS).to_csv(path, index=False, encoding="utf-8-sig")
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------
# Import sheets
# ---------------------------------------------------------------------------
def read_annotations(paths: list[Path], taxonomy: dict) -> tuple[pd.DataFrame, list[str]]:
    """Read filled sheets into one frame (column ``annotator``) and collect validation errors."""
    frames, errors = [], []
    allowed_ents = set(taxonomy["entities"])
    for path in paths:
        k = int(Path(path).stem.split("_")[-1])
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
        df["annotator"] = k
        for f in LABEL_FIELDS:
            df[f] = df[f].str.strip().str.lower()
        # old sub-intent names (merged in taxonomy revision 1.1) are accepted and renamed
        df["sub_intent"] = [merge_sub_intent(i, s, taxonomy) for i, s in zip(df["intent"], df["sub_intent"])]
        for _, r in df.iterrows():
            where = f"{Path(path).name} row {r['row']}"
            if r["intent"] not in taxonomy["intents"]:
                errors.append(f"{where}: unknown intent '{r['intent']}'")
            elif r["sub_intent"] not in taxonomy["intents"][r["intent"]]:
                errors.append(f"{where}: sub_intent '{r['sub_intent']}' not in intent '{r['intent']}'")
            if r["sentiment"] not in taxonomy["sentiment"]:
                errors.append(f"{where}: bad sentiment '{r['sentiment']}'")
            if r["urgency"] not in taxonomy["urgency"]:
                errors.append(f"{where}: bad urgency '{r['urgency']}'")
            _, ent_err = cell_to_entities(r["entities"], allowed_ents)
            errors += [f"{where}: {e}" for e in ent_err]
        frames.append(df)
    return pd.concat(frames, ignore_index=True), errors


def _entity_set(cell: str, allowed: set[str]) -> set[tuple[str, str]]:
    ents, _ = cell_to_entities(cell, allowed)
    return {(e["label"], e["text"].lower()) for e in ents}


def entity_f1(gold: list[set], pred: list[set]) -> float:
    """Micro F1 over (label, text) pairs, per item sets."""
    tp = sum(len(g & p) for g, p in zip(gold, pred))
    n_pred = sum(len(p) for p in pred)
    n_gold = sum(len(g) for g in gold)
    if n_pred == 0 and n_gold == 0:
        return 1.0
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / n_gold if n_gold else 0.0
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def inter_annotator_agreement(ann: pd.DataFrame, taxonomy: dict) -> dict:
    """Cohen's kappa on the overlap rows (pairs pooled) + per-pair kappa for intent."""
    from sklearn.metrics import cohen_kappa_score

    ov = ann[ann["pair"] != ""].sort_values(["id", "annotator"])
    a = ov.groupby("id").nth(0).set_index("id")
    b = ov.groupby("id").nth(1).set_index("id")
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    a_full = a["intent"] + "/" + a["sub_intent"]
    b_full = b["intent"] + "/" + b["sub_intent"]
    allowed = set(taxonomy["entities"])
    res = {
        "n_overlap_items": int(len(common)),
        "kappa": {
            "intent": float(cohen_kappa_score(a["intent"], b["intent"])),
            "sub_intent": float(cohen_kappa_score(a_full, b_full)),
            "sentiment": float(cohen_kappa_score(a["sentiment"], b["sentiment"])),
            "urgency": float(cohen_kappa_score(a["urgency"], b["urgency"])),
            "urgency_quadratic": float(cohen_kappa_score(
                a["urgency"].map(taxonomy["urgency"].index), b["urgency"].map(taxonomy["urgency"].index),
                weights="quadratic")),
        },
        "raw_agreement": {f: float((a[f] == b[f]).mean()) for f in LABEL_FIELDS},
        "entity_f1": entity_f1([_entity_set(x, allowed) for x in a["entities"]],
                               [_entity_set(x, allowed) for x in b["entities"]]),
        "per_pair_intent_kappa": {},
    }
    for pair, g in ov.groupby("pair"):
        ga = g.groupby("id").nth(0).set_index("id")
        gb = g.groupby("id").nth(1).set_index("id")
        idx = ga.index.intersection(gb.index)
        if len(idx) > 1:
            res["per_pair_intent_kappa"][pair] = float(cohen_kappa_score(ga.loc[idx, "intent"], gb.loc[idx, "intent"]))
    return res


def disagreements(ann: pd.DataFrame) -> pd.DataFrame:
    """Overlap rows where the annotators disagree on any label field or on entities."""
    ov = ann[ann["pair"] != ""]
    cols = LABEL_FIELDS + ["entities"]
    wide = ov.pivot_table(index=["id", "text"], columns="annotator", values=cols, aggfunc="first")
    rows = []
    for (item_id, text), r in wide.iterrows():
        vals = {c: r[c].dropna().tolist() for c in cols}
        if any(len(set(v)) > 1 for v in vals.values()):
            rows.append({"id": item_id, "text": text,
                         **{f"{c}_options": " || ".join(map(str, v)) for c, v in vals.items()},
                         **{c: "" for c in cols}})
    return pd.DataFrame(rows)


def resolve_gold(ann: pd.DataFrame, adjudication: pd.DataFrame | None = None) -> pd.DataFrame:
    """One final row per item: adjudicated values if given, otherwise the first annotator (lowest id)."""
    first = ann.sort_values(["id", "annotator"]).groupby("id", as_index=False).first()
    first["needs_adjudication"] = False
    ov = ann[ann["pair"] != ""]
    if len(ov):
        cols = LABEL_FIELDS + ["entities"]
        n_unique = ov.groupby("id")[cols].nunique().max(axis=1)
        first.loc[first["id"].isin(n_unique[n_unique > 1].index), "needs_adjudication"] = True
    if adjudication is not None and len(adjudication):
        adj = adjudication.fillna("").set_index("id")
        for i, r in first.iterrows():
            if r["id"] in adj.index:
                for c in LABEL_FIELDS + ["entities"]:
                    v = str(adj.loc[r["id"], c]).strip()
                    if v:
                        first.at[i, c] = v.lower() if c in LABEL_FIELDS else v
                first.at[i, "needs_adjudication"] = False
    return first


def gold_rows(resolved: pd.DataFrame, silver_by_id: dict[str, dict], taxonomy: dict) -> tuple[list[dict], int]:
    """Contract rows for the gold set (entities converted to spans). Returns ``(rows, n_dropped_entities)``."""
    rows, n_dropped = [], 0
    allowed = set(taxonomy["entities"])
    for _, r in resolved.iterrows():
        base = silver_by_id[r["id"]]
        ents, _ = cell_to_entities(r["entities"], allowed)
        spans, dropped = entities_to_spans(base["text"], ents)
        n_dropped += len(dropped)
        rows.append({
            "id": r["id"], "conversation_id": base["conversation_id"], "turn_idx": base["turn_idx"],
            "context": base.get("context", []), "text": base["text"],
            **{f: r[f] for f in LABEL_FIELDS}, "entities": spans,
            "label_source": "human", "split": "test",
            "annotator": int(r["annotator"]), "needs_adjudication": bool(r["needs_adjudication"]),
        })
    return rows, n_dropped


def llm_vs_gold(gold: list[dict], silver_by_id: dict[str, dict], taxonomy: dict) -> dict:
    """How well do LLM (silver) labels match the human gold labels? (the 'ceiling' of silver training data)."""
    from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

    pairs = [(g, silver_by_id[g["id"]]) for g in gold if g["id"] in silver_by_id]
    res: dict = {"n": len(pairs)}
    for f in LABEL_FIELDS:
        if f == "sub_intent":
            y = [g["intent"] + "/" + g[f] for g, _ in pairs]
            p = [s["intent"] + "/" + s[f] for _, s in pairs]
        else:
            y = [g[f] for g, _ in pairs]
            p = [s[f] for _, s in pairs]
        res[f] = {
            "accuracy": float(accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
            "kappa": float(cohen_kappa_score(y, p)),
        }
    to_set = lambda ents: {(e["label"], e["start"], e["end"]) for e in ents}  # noqa: E731
    res["entities_strict_f1"] = entity_f1([to_set(g["entities"]) for g, _ in pairs],
                                          [to_set(s["entities"]) for _, s in pairs])
    return res


# ---------------------------------------------------------------------------
# CLI hooks
# ---------------------------------------------------------------------------
def _paths() -> tuple[Path, Path, Path]:
    cfg = load_config("data")
    return ROOT / cfg["processed_dir"], ROOT / cfg.get("annotation_dir", "data/annotation"), ROOT / "reports" / "metrics"


def run_annotation_export(blind_overlap: bool = True) -> list[Path]:
    """Create batch_<k>.csv from the gold pool of silver_labeled.jsonl."""
    cfg = load_config("data")
    processed, ann_dir, _ = _paths()
    silver = read_jsonl(processed / "silver_labeled.jsonl")
    rows = [r for r in silver if r.get("pool") == "gold"]
    a = cfg.get("annotation", {})
    paths = make_annotation_batches(rows, ann_dir, a.get("n_annotators", 5), a.get("overlap_per_pair", 15),
                                    cfg["seed"], blind_overlap)
    print(f"[gold] {len(rows)} gold items -> {[p.name for p in paths]}")
    return paths


def run_gold_import(strict: bool = True) -> Path:
    """Read filled sheets -> kappa, disagreements.csv, gold.jsonl, labeling_agreement.json."""
    taxonomy = load_config("taxonomy")
    processed, ann_dir, metrics_dir = _paths()
    paths = sorted(ann_dir.glob("batch_*.csv"))
    ann, errors = read_annotations(paths, taxonomy)
    if errors:
        print("[gold] validation errors:\n  " + "\n  ".join(errors[:50]))
        if strict:
            raise ValueError(f"{len(errors)} errors in annotation sheets; fix them or run with strict=False")
    iaa = inter_annotator_agreement(ann, taxonomy)
    disagreements(ann).to_csv(ann_dir / "disagreements.csv", index=False, encoding="utf-8-sig")
    adj_path = ann_dir / "adjudication.csv"
    adj = pd.read_csv(adj_path, dtype=str, encoding="utf-8-sig") if adj_path.exists() else None
    resolved = resolve_gold(ann, adj)
    silver_by_id = {r["id"]: r for r in read_jsonl(processed / "silver_labeled.jsonl")}
    rows, n_dropped = gold_rows(resolved, silver_by_id, taxonomy)
    out = processed / "gold.jsonl"
    write_jsonl(rows, out)
    report = {"inter_annotator": iaa, "llm_vs_gold": llm_vs_gold(rows, silver_by_id, taxonomy),
              "n_gold": len(rows), "needs_adjudication": int(sum(r["needs_adjudication"] for r in rows)),
              "dropped_entities": n_dropped}
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "labeling_agreement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2)[:2500])
    return out


# ---------------------------------------------------------------------------
# Assisted gold: partial human sheet + a second, stronger LLM annotator
# ---------------------------------------------------------------------------
def _agreement(ref: list[dict], other: list[dict]) -> dict:
    """Accuracy / macro-F1 / kappa of ``other`` against ``ref`` (same item order, contract rows)."""
    from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

    res: dict = {"n": len(ref)}
    for f in LABEL_FIELDS:
        key = (lambda r: r["intent"] + "/" + r[f]) if f == "sub_intent" else (lambda r, f=f: r[f])
        y, p = [key(r) for r in ref], [key(r) for r in other]
        res[f] = {"accuracy": float(accuracy_score(y, p)),
                  "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
                  "kappa": float(cohen_kappa_score(y, p))}
    to_set = lambda ents: {(e["label"], e["start"], e["end"]) for e in ents}  # noqa: E731
    res["entities_strict_f1"] = entity_f1([to_set(r["entities"]) for r in ref], [to_set(r["entities"]) for r in other])
    return res


def run_gold_assisted(human_sheet: Path, human_rows: int, assistant_path: Path,
                      assistant_name: str = "claude-opus-5.5") -> Path:
    """Build gold.jsonl when the team did not finish the sheets.

    * items reviewed by a person (rows ``1..human_rows`` of ``human_sheet``) -> ``label_source = "human"``;
    * every other gold-pool item -> labels of a second LLM annotator (``assistant_path``, JSONL with
      id/intent/sub_intent/sentiment/urgency/entities-cell), ``label_source = "llm"``, ``annotator = assistant_name``.
      That annotator labelled blind (no Qwen silver labels shown), so its agreement with the human rows
      and with Qwen is a fair estimate.

    Writes ``data/processed/gold.jsonl`` and ``reports/metrics/labeling_agreement.json``
    (assistant vs human, Qwen vs human on the human rows; Qwen vs assistant on all items).
    """
    taxonomy = load_config("taxonomy")
    processed, _, metrics_dir = _paths()
    allowed = set(taxonomy["entities"])
    silver_by_id = {r["id"]: r for r in read_jsonl(processed / "silver_labeled.jsonl")}
    pool = [r for r in silver_by_id.values() if r.get("pool") == "gold"]

    def make_row(item_id: str, lab: dict, source: str, annotator: str) -> dict:
        base = silver_by_id[item_id]
        lab = {f: str(lab[f]).strip().lower() for f in LABEL_FIELDS} | {"entities": lab.get("entities", "")}
        lab["sub_intent"] = merge_sub_intent(lab["intent"], lab["sub_intent"], taxonomy)
        if lab["intent"] not in taxonomy["intents"] or lab["sub_intent"] not in taxonomy["intents"][lab["intent"]]:
            raise ValueError(f"{item_id}: bad intent/sub_intent {lab['intent']}/{lab['sub_intent']}")
        if lab["sentiment"] not in taxonomy["sentiment"] or lab["urgency"] not in taxonomy["urgency"]:
            raise ValueError(f"{item_id}: bad sentiment/urgency {lab['sentiment']}/{lab['urgency']}")
        ents, err = cell_to_entities(lab["entities"], allowed)
        if err:
            raise ValueError(f"{item_id}: {err}")
        spans, _ = entities_to_spans(base["text"], ents)
        return {"id": item_id, "conversation_id": base["conversation_id"], "turn_idx": base["turn_idx"],
                "context": base.get("context", []), "text": base["text"],
                **{f: lab[f] for f in LABEL_FIELDS}, "entities": spans,
                "label_source": source, "split": "test", "annotator": annotator}

    sheet = pd.read_csv(human_sheet, encoding="utf-8-sig", dtype=str).fillna("")
    sheet = sheet[sheet["row"].astype(int) <= human_rows]
    human = {r["id"]: make_row(r["id"], r, "human", "human") for _, r in sheet.iterrows()}
    assistant = {r["id"]: make_row(r["id"], r, "llm", assistant_name) for r in read_jsonl(assistant_path)}
    missing = [r["id"] for r in pool if r["id"] not in human and r["id"] not in assistant]
    if missing:
        raise ValueError(f"{len(missing)} gold items have no labels, e.g. {missing[:3]}")

    gold = [human.get(r["id"]) or assistant[r["id"]] for r in sorted(pool, key=lambda r: r["id"])]
    qwen = {i: make_row(i, {**r, "entities": entities_to_cell(r["entities"])}, "llm", "qwen")
            for i, r in silver_by_id.items() if r.get("pool") == "gold"}
    h_ids = sorted(human)
    a_ids = sorted(assistant)
    report = {
        "n_gold": len(gold),
        "label_source": {"human": len(human), "llm": len(gold) - len(human)},
        "assistant_annotator": assistant_name,
        "note": "Team annotation was not finished: one person reviewed the first rows of batch_1, the rest of "
                "the gold pool was labelled blind by a second, stronger LLM. Inter-human kappa is not available.",
        f"{assistant_name}_vs_human": _agreement([human[i] for i in h_ids], [assistant[i] for i in h_ids if i in assistant]),
        "qwen_vs_human": _agreement([human[i] for i in h_ids], [qwen[i] for i in h_ids]),
        f"qwen_vs_{assistant_name}": _agreement([assistant[i] for i in a_ids], [qwen[i] for i in a_ids]),
    }
    out = processed / "gold.jsonl"
    write_jsonl(gold, out)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "labeling_agreement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2)[:3000])
    return out
