"""Retrieval evaluation on ``data/eval/retrieval_dev.jsonl`` and the ``eval-retrieval`` command.

Eval example format (one JSON per line)::

    {"id": "dev-001", "query": "...", "context": [{"speaker": "agent", "text": "..."}],
     "intent": "mobile_data", "sub_intent": "slow_speed", "relevant_kb_ids": ["KB-016"],
     "answerable": true, "source": "corpus | paraphrase | paraphrase_context",
     "conversation_id": "...", "turn_idx": 5}

``answerable: false`` (empty ``relevant_kb_ids``) marks questions about topics that are not
in the KB: they are excluded from Recall/MRR and used only for refusal statistics.

Metric file: ``reports/metrics/retrieval_<name>.json`` with
``task, model, config, seed, git_commit, split, metrics{recall@1, recall@3, recall@5, mrr@10, ...}``.
"""

from __future__ import annotations

import json
import random
import subprocess
import time
from collections import defaultdict
from typing import Any

import numpy as np

from triage.retrieval.kb import resolve_path
from triage.retrieval.metrics import latency_stats, ranking_metrics, refusal_stats
from triage.retrieval.retriever import Retriever
from triage.retrieval.text import build_query
from triage.utils import ROOT, load_config, set_seed


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def load_eval_set(path: str) -> list[dict[str, Any]]:
    with resolve_path(path).open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for r in rows:
        r.setdefault("context", [])
        r.setdefault("answerable", bool(r.get("relevant_kb_ids")))
    return rows


def noisy_intents(examples: list[dict[str, Any]], p: float, intents: list[str], seed: int = 42) -> list[str]:
    """Simulate classifier errors: replace the gold intent with a random other intent with probability p."""
    rng = random.Random(seed)
    out = []
    for ex in examples:
        gold = ex["intent"]
        if rng.random() < p:
            out.append(rng.choice([i for i in intents if i != gold]))
        else:
            out.append(gold)
    return out


def evaluate(
    retriever: Retriever,
    examples: list[dict[str, Any]],
    ks: list[int] | None = None,
    intents: list[str | None] | None = None,
    k_refusal: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run the retriever on every example.

    Args:
        retriever: configured retriever (method / intent filter / rerank come from its config).
        examples: eval rows (see module docstring).
        ks: cut-offs for Recall@k (default 1, 3, 5, 10).
        intents: intent passed to ``search`` for each example (None = no intent). Use the gold
            ``ex["intent"]``, classifier predictions, or :func:`noisy_intents`.
        k_refusal: the best score is taken over the top ``k_refusal`` hits (default ``top_k``).

    Returns:
        ``(metrics, predictions)``; predictions keep the top-10 per query for error analysis.
    """
    ks = ks or [1, 3, 5, 10]
    k_max = max(max(ks), 10)
    k_refusal = k_refusal or retriever.top_k
    intents = intents if intents is not None else [None] * len(examples)
    qcfg = retriever.cfg.get("query")

    preds, latencies = [], []
    for ex, intent in zip(examples, intents):
        t0 = time.perf_counter()
        query = build_query(ex["query"], ex.get("context"), qcfg)
        items = retriever.score_all(query, intent)[:k_max]
        latencies.append((time.perf_counter() - t0) * 1000)
        ranked = [it["kb_id"] for it in items]
        relevant = set(ex.get("relevant_kb_ids") or [])
        hit_rank = next((i + 1 for i, r in enumerate(ranked) if r in relevant), None)
        preds.append(
            {
                "id": ex["id"],
                "source": ex.get("source"),
                "answerable": ex["answerable"],
                "intent": ex.get("intent"),
                "intent_used": intent,
                "query": query,
                "relevant_kb_ids": sorted(relevant),
                "hit_rank": hit_rank,
                "best_score": max(it["score"] for it in items[:k_refusal]),
                "top": [{"kb_id": it["kb_id"], "score": round(it["score"], 4), "intent": it["intent"]} for it in items],
            }
        )

    ans = [p for p in preds if p["answerable"]]
    metrics: dict[str, Any] = ranking_metrics(
        [[t["kb_id"] for t in p["top"]] for p in ans], [set(p["relevant_kb_ids"]) for p in ans], ks
    )
    metrics["n_unanswerable"] = len(preds) - len(ans)

    def _sub(rows: list[dict[str, Any]]) -> dict[str, float]:
        m = ranking_metrics([[t["kb_id"] for t in p["top"]] for p in rows], [set(p["relevant_kb_ids"]) for p in rows], [1, 5])
        return {k: round(v, 4) for k, v in m.items() if k in ("n", "recall@1", "recall@5", "mrr@10")}

    by_source, by_intent = defaultdict(list), defaultdict(list)
    for p in ans:
        by_source[p["source"]].append(p)
        by_intent[p["intent"]].append(p)
    metrics["by_source"] = {s: _sub(rows) for s, rows in sorted(by_source.items())}
    metrics["by_intent"] = {s: _sub(rows) for s, rows in sorted(by_intent.items())}
    metrics["refusal"] = refusal_stats(
        [p["best_score"] for p in ans], [p["best_score"] for p in preds if not p["answerable"]]
    )
    metrics["latency"] = latency_stats(latencies)
    metrics["latency_note"] = "end-to-end search per query on the eval machine; model caches may make repeated runs faster"
    return metrics, preds


def write_report(
    name: str, retriever: Retriever, metrics: dict[str, Any], split: str = "dev", extra: dict[str, Any] | None = None
) -> str:
    cfg = retriever.cfg
    out_dir = resolve_path(cfg.get("eval", {}).get("metrics_dir", "reports/metrics"))
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "task": "retrieval",
        "model": name,
        "config": {k: v for k, v in cfg.items() if k != "eval"},
        "seed": int(cfg.get("eval", {}).get("seed", 42)),
        "git_commit": git_commit(),
        "split": split,
        "metrics": metrics,
    }
    if extra:
        report.update(extra)
    path = out_dir / f"retrieval_{name}.json"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return str(path)


def write_predictions(name: str, retriever: Retriever, preds: list[dict[str, Any]], split: str = "dev") -> str:
    out_dir = resolve_path(retriever.cfg.get("eval", {}).get("predictions_dir", "reports/retrieval"))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}_{split}_predictions.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    return str(path)


def misses(preds: list[dict[str, Any]], k: int = 5) -> list[dict[str, Any]]:
    """Answerable queries whose relevant article is not in the top-k (for error analysis)."""
    return [p for p in preds if p["answerable"] and (p["hit_rank"] is None or p["hit_rank"] > k)]


def benchmark_latency(retriever: Retriever, queries: list[str], intent: str | None = None, k: int = 5) -> dict[str, float]:
    """Latency of ``search`` with cold model caches (each query is new to the encoder)."""
    lat = []
    for q in queries:
        if retriever.c.dense is not None:
            retriever.c.dense._query_cache.clear()
        if retriever.c.reranker is not None:
            retriever.c.reranker._cache.clear()
        t0 = time.perf_counter()
        retriever.search(q, intent=intent, k=k)
        lat.append((time.perf_counter() - t0) * 1000)
    return latency_stats(lat)


def summary_row(name: str, metrics: dict[str, Any]) -> dict[str, Any]:
    """One row for a comparison table."""
    row = {"name": name}
    for key in ("recall@1", "recall@3", "recall@5", "recall@10", "mrr@10"):
        row[key] = round(metrics.get(key, float("nan")), 4)
    ref = metrics.get("refusal", {})
    row["refusal_auroc"] = None if ref.get("auroc") is None else round(ref["auroc"], 4)
    row["refusal_threshold"] = ref.get("suggested_threshold")
    row["p95_ms"] = round(metrics.get("latency", {}).get("p95_ms", float("nan")), 2)
    return row


def run_variant(
    base: Retriever,
    examples: list[dict[str, Any]],
    name: str,
    overrides: dict[str, Any] | None = None,
    intents: list[str | None] | str | None = None,
    write: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], Retriever]:
    """Evaluate one configuration variant (used by the Colab notebook).

    Args:
        base: loaded retriever whose models are shared with the variant.
        name: variant name (metric file ``retrieval_<name>.json`` if ``write``).
        overrides: config changes (see :meth:`Retriever.with_overrides`).
        intents: ``"gold"`` to use gold intents (and turn the intent filter on), a list of
            intents, or None (no intent, intent filter off).
    """
    overrides = dict(overrides or {})
    if isinstance(intents, str) and intents == "gold":
        intents = [ex["intent"] for ex in examples]
    overrides.setdefault("use_intent_filter", intents is not None)
    r = base.with_overrides(**overrides)
    metrics, preds = evaluate(r, examples, list(r.cfg.get("eval", {}).get("ks", [1, 3, 5, 10])), intents=intents)
    if write:
        write_report(name, r, metrics)
        write_predictions(name, r, preds)
    return summary_row(name, metrics), metrics, preds, r


def recall_curve(preds: list[dict[str, Any]], max_k: int = 10) -> dict[int, float]:
    """Recall@k for k = 1..max_k (helps to choose how many articles to give the generator)."""
    ans = [p for p in preds if p["answerable"]]
    return {
        k: round(float(np.mean([p["hit_rank"] is not None and p["hit_rank"] <= k for p in ans])), 4)
        for k in range(1, max_k + 1)
    }


def run_eval_retrieval(
    config_name: str = "retrieval",
    methods: list[str] | None = None,
    intent_modes: tuple[str, ...] = ("none", "gold"),
    rerank: bool | None = None,
    overrides: dict[str, Any] | None = None,
    noise_sweep: bool = False,
    write: bool = True,
) -> dict[str, dict[str, Any]]:
    """CLI hook for ``eval-retrieval``.

    Args:
        config_name: config under ``configs/`` (default ``retrieval``).
        methods: methods to evaluate (default: the configured ``method``). Locally only
            ``bm25`` runs on CPU; ``dense``/``hybrid``/rerank are for Colab.
        intent_modes: ``none`` - no intent; ``gold`` - gold intent from the eval set
            (upper bound of the intent filter; in the pipeline the classifier intent is used).
        rerank: force the reranker on/off (None = as in the config).
        overrides: config keys to replace (e.g. ``{"hybrid": {"weights": {...}}}``).
        noise_sweep: also evaluate the intent filter with simulated classifier errors
            (``eval.intent_noise_p``) and write ``retrieval_<method>_intent_noise.json``.
        write: write metric files and predictions.

    Returns:
        ``{name: metrics}`` for every evaluated variant.
    """
    cfg = load_config(config_name)
    cfg.update(overrides or {})
    if rerank is not None:
        cfg["rerank"] = {**cfg.get("rerank", {}), "enabled": rerank}
    eval_cfg = cfg.get("eval", {})
    seed = int(eval_cfg.get("seed", 42))
    set_seed(seed)
    examples = load_eval_set(eval_cfg.get("dev_path", "data/eval/retrieval_dev.jsonl"))
    ks = list(eval_cfg.get("ks", [1, 3, 5, 10]))
    methods = methods or [cfg.get("method", "bm25")]

    base = Retriever.load({**cfg, "method": methods[0]})
    results: dict[str, dict[str, Any]] = {}
    for method in methods:
        for mode in intent_modes:
            r = base.with_overrides(method=method, use_intent_filter=(mode == "gold"))
            intents = [ex["intent"] for ex in examples] if mode == "gold" else None
            metrics, preds = evaluate(r, examples, ks, intents=intents)
            metrics["intent_source"] = mode
            results[r.name] = metrics
            print(
                f"[eval-retrieval] {r.name:24s} R@1={metrics['recall@1']:.3f} R@3={metrics['recall@3']:.3f} "
                f"R@5={metrics['recall@5']:.3f} MRR@10={metrics['mrr@10']:.3f} "
                f"refusal_auroc={metrics['refusal'].get('auroc')} p95={metrics['latency'].get('p95_ms', 0):.1f}ms"
            )
            if write:
                print(f"[eval-retrieval]   -> {write_report(r.name, r, metrics)}")
                write_predictions(r.name, r, preds)

        if noise_sweep:
            r = base.with_overrides(method=method, use_intent_filter=True)
            # wrong intents are drawn from the KB's own intents (= the taxonomy the KB is labeled for)
            all_intents = sorted({a.intent for a in r.articles})
            sweep = {}
            for p in eval_cfg.get("intent_noise_p", [0.0, 0.1, 0.2, 0.3, 0.5]):
                m, _ = evaluate(r, examples, ks, intents=noisy_intents(examples, float(p), all_intents, seed))
                sweep[str(p)] = {k: round(m[k], 4) for k in ("recall@1", "recall@3", "recall@5", "mrr@10")}
                print(f"[eval-retrieval] {r.name} intent_noise_p={p}: R@1={m['recall@1']:.3f} R@5={m['recall@5']:.3f}")
            no_intent = results.get(method) or evaluate(base.with_overrides(method=method, use_intent_filter=False), examples, ks)[0]
            sweep["no_intent_filter"] = {k: round(no_intent[k], 4) for k in ("recall@1", "recall@3", "recall@5", "mrr@10")}
            results[f"{r.name}_noise"] = sweep
            if write:
                write_report(f"{r.name}_noise", r, {"intent_noise_sweep": sweep}, extra={"note": "gold intent replaced by a random wrong intent with probability p"})
    return results
