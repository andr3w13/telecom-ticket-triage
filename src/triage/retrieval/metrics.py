"""Retrieval metrics: Recall@k, MRR@k and refusal-threshold statistics.

Definitions (per query, then averaged over answerable queries):

* ``recall@k`` (hit rate) - 1 if at least one relevant article is in the top-k. A query
  may list several acceptable articles (``relevant_kb_ids``); any of them answers it.
  This is the main metric (target Recall@5 >= 0.90).
* ``strict_recall@k`` - share of *all* relevant articles found in the top-k.
* ``mrr@k`` - 1 / rank of the first relevant article (0 if not in the top-k).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return float(any(r in relevant for r in ranked[:k]))


def strict_recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def mrr_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    for i, r in enumerate(ranked[:k]):
        if r in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ranking_metrics(rankings: list[list[str]], relevants: list[set[str]], ks: list[int]) -> dict[str, float]:
    """Average Recall@k, strict Recall@k and MRR@10 over queries (answerable only)."""
    out: dict[str, float] = {"n": len(rankings)}
    if not rankings:
        return out
    for k in ks:
        out[f"recall@{k}"] = float(np.mean([recall_at_k(r, rel, k) for r, rel in zip(rankings, relevants)]))
    for k in ks:
        out[f"strict_recall@{k}"] = float(np.mean([strict_recall_at_k(r, rel, k) for r, rel in zip(rankings, relevants)]))
    out["mrr@10"] = float(np.mean([mrr_at_k(r, rel, 10) for r, rel in zip(rankings, relevants)]))
    return out


def roc_auc(pos: list[float], neg: list[float]) -> float | None:
    """Probability that a random positive scores higher than a random negative (ties = 0.5)."""
    if not pos or not neg:
        return None
    p, n = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((p > n).sum() + 0.5 * (p == n).sum()) / (p.size * n.size))


def refusal_stats(answerable_scores: list[float], unanswerable_scores: list[float]) -> dict[str, Any]:
    """How well the best retrieval score separates answerable from unanswerable queries.

    The suggested threshold maximizes balanced accuracy (mean of the share of answerable
    queries kept and the share of unanswerable queries refused). It is a *starting point*
    for P5: the final threshold should be tuned on the dev part of the generation eval.
    """
    out: dict[str, Any] = {
        "n_answerable": len(answerable_scores),
        "n_unanswerable": len(unanswerable_scores),
        "mean_best_score_answerable": float(np.mean(answerable_scores)) if answerable_scores else None,
        "mean_best_score_unanswerable": float(np.mean(unanswerable_scores)) if unanswerable_scores else None,
        "auroc": roc_auc(answerable_scores, unanswerable_scores),
    }
    if answerable_scores and unanswerable_scores:
        a, u = np.asarray(answerable_scores), np.asarray(unanswerable_scores)
        best = (-1.0, 0.0, 0.0, 0.0)
        for t in np.unique(np.concatenate([a, u])):
            keep, refuse = float((a >= t).mean()), float((u < t).mean())
            bal = (keep + refuse) / 2
            if bal > best[0]:
                best = (bal, float(t), keep, refuse)
        out.update(
            {
                "suggested_threshold": round(best[1], 4),
                "balanced_accuracy": round(best[0], 4),
                "answerable_kept": round(best[2], 4),
                "unanswerable_refused": round(best[3], 4),
            }
        )
    return out


def latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {}
    arr = np.asarray(latencies_ms)
    return {"p50_ms": float(np.percentile(arr, 50)), "p95_ms": float(np.percentile(arr, 95)), "mean_ms": float(arr.mean())}
