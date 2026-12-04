"""Retriever: BM25 / dense / hybrid (RRF) + optional reranker + soft intent filter.

Usage::

    from triage.retrieval import Retriever
    from triage.utils import load_config

    retriever = Retriever.load(load_config("retrieval"))
    hits = retriever.search("my internet is very slow since monday", intent="mobile_data", k=5)

Score scale (every method returns ``ArticleHit.score`` in [0, 1]):

* ``bm25``   - ``s / (s + score_norm_k)`` of the raw BM25 score;
* ``dense``  - cosine similarity of normalized embeddings, clipped to [0, 1];
* ``hybrid`` - ranking by weighted Reciprocal Rank Fusion, but the *reported* score is the
  weighted mean of the normalized BM25 and dense scores (RRF values themselves depend only
  on ranks and cannot be thresholded);
* ``+rerank`` - sigmoid probability of the cross-encoder (replaces the score above).

The intent filter changes only the *order* of hits, never the reported score, so the
refusal threshold does not depend on the classifier. The hit list is ordered by ranking;
for a refusal threshold use ``max(hit.score for hit in hits)``.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from triage.retrieval.bm25 import BM25Index
from triage.retrieval.kb import load_kb
from triage.retrieval.text import article_to_text, build_query
from triage.schemas import ArticleHit, KBArticle

logger = logging.getLogger(__name__)

METHODS = ("bm25", "dense", "hybrid")
DEFAULT_INDEX_FIELDS = {"title": 1, "symptoms": 1}
DEFAULT_RERANK_FIELDS = {"title": 1, "symptoms": 1, "steps": 1}
DENSE_MODEL_KEYS = ("model", "query_instruction", "passage_prefix", "device", "max_seq_length")


def _dense_fields(cfg: dict[str, Any]) -> dict[str, float]:
    """Article fields for the dense index: ``dense.index_fields`` or the global ``index_fields``."""
    return (cfg.get("dense") or {}).get("index_fields") or cfg.get("index_fields") or DEFAULT_INDEX_FIELDS


def _rerank_fields(cfg: dict[str, Any]) -> dict[str, float]:
    return (cfg.get("rerank") or {}).get("index_fields") or DEFAULT_RERANK_FIELDS


def rrf_scores(rankings: list[np.ndarray], weights: list[float], k: int = 60) -> np.ndarray:
    """Weighted Reciprocal Rank Fusion.

    Args:
        rankings: for each ranker, an array ``rank[i]`` (0 = best) for every document i.
        weights: weight of each ranker.
        k: RRF constant (60 is the value from the original paper).

    Returns:
        ``sum_r w_r / (k + rank_r(i) + 1)`` for every document.
    """
    total = np.zeros(len(rankings[0]), dtype=float)
    for ranks, w in zip(rankings, weights):
        total += w / (k + ranks + 1.0)
    return total


def ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    """Rank of each document (0 = highest score). Ties are broken by document order."""
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(scores))
    return ranks


@dataclass
class _Components:
    """Loaded heavy objects that can be shared between Retriever variants."""

    articles: list[KBArticle]
    bm25: BM25Index | None = None
    dense: Any = None  # DenseEncoder
    dense_kb_emb: np.ndarray | None = None
    reranker: Any = None  # CrossEncoderReranker
    rerank_texts: list[str] = field(default_factory=list)


class Retriever:
    """Searches the KB. Create it with :meth:`load`; see the module docstring for scores."""

    def __init__(self, cfg: dict[str, Any], components: _Components):
        self.cfg = cfg
        self.c = components
        self.articles = components.articles
        self.method = cfg.get("method", "bm25")
        self.top_k = int(cfg.get("top_k", 5))
        self._id_to_idx = {a.kb_id: i for i, a in enumerate(self.articles)}

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, cfg: dict[str, Any], components: _Components | None = None) -> "Retriever":
        """Build a retriever from the ``configs/retrieval.yaml`` dict.

        Only what the configured method needs is loaded: BM25 always (cheap, also used as a
        fallback), the dense encoder for ``dense``/``hybrid``, the reranker if
        ``rerank.enabled``. ``components`` lets variants share already loaded models (used
        by :meth:`with_overrides` in evaluation sweeps).
        """
        cfg = copy.deepcopy(cfg)
        method = cfg.get("method")
        if method is None:  # backward compatibility with the CP0 config (methods: [...])
            method = (cfg.get("methods") or ["bm25"])[0]
        if method not in METHODS:
            raise ValueError(f"Unknown retrieval method '{method}', expected one of {METHODS}")
        cfg["method"] = method

        if components is None:
            components = _Components(articles=load_kb(cfg.get("kb_path", "kb/kb.jsonl")))
        if not components.articles:
            raise ValueError("KB is empty")
        fields = cfg.get("index_fields") or DEFAULT_INDEX_FIELDS
        if components.bm25 is None:
            components.bm25 = BM25Index(components.articles, cfg.get("bm25", {}), fields)

        needs_dense = method in ("dense", "hybrid")
        rerank_cfg = cfg.get("rerank", {}) or {}
        if needs_dense or rerank_cfg.get("enabled"):
            from triage.retrieval.dense import dense_available

            if not dense_available():
                if not cfg.get("fallback_to_bm25", True):
                    raise ImportError("sentence-transformers is required for dense/hybrid/rerank")
                logger.warning("sentence-transformers not available: falling back to BM25 without reranker")
                cfg["method"], needs_dense = "bm25", False
                cfg["rerank"] = {**rerank_cfg, "enabled": False}
                rerank_cfg = cfg["rerank"]

        if needs_dense:
            if components.dense is None:
                from triage.retrieval.dense import DenseEncoder

                components.dense = DenseEncoder(cfg.get("dense", {}) or {})
            if components.dense_kb_emb is None:
                texts = [article_to_text(a, _dense_fields(cfg), repeat=False) for a in components.articles]
                components.dense_kb_emb = components.dense.encode_passages(texts)
        if rerank_cfg.get("enabled") and components.reranker is None:
            from triage.retrieval.rerank import CrossEncoderReranker

            components.reranker = CrossEncoderReranker(rerank_cfg)
        if rerank_cfg.get("enabled") and not components.rerank_texts:
            components.rerank_texts = [
                article_to_text(a, _rerank_fields(cfg), repeat=False) for a in components.articles
            ]
        return cls(cfg, components)

    def with_overrides(self, **overrides: Any) -> "Retriever":
        """A new Retriever with some config keys replaced, sharing loaded models.

        Nested dicts are merged one level deep, e.g.
        ``r.with_overrides(method="hybrid", intent_filter={"boost": 0.5})``
        (``index_fields`` is replaced as a whole).
        Changing ``index_fields`` or ``bm25`` rebuilds the BM25 index (cheap).
        """
        cfg = copy.deepcopy(self.cfg)
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(cfg.get(key), dict) and key != "index_fields":
                cfg[key] = {**cfg[key], **value}
            else:
                cfg[key] = value
        comps = copy.copy(self.c)  # shallow: models are shared, attributes can be replaced
        old, new = self.cfg, cfg
        if old.get("index_fields") != new.get("index_fields") or old.get("bm25") != new.get("bm25"):
            comps.bm25 = None
        old_d, new_d = old.get("dense") or {}, new.get("dense") or {}
        if any(old_d.get(k) != new_d.get(k) for k in DENSE_MODEL_KEYS):
            comps.dense, comps.dense_kb_emb = None, None  # another model: reload
        elif _dense_fields(old) != _dense_fields(new):
            comps.dense_kb_emb = None  # same model, new article texts
        old_r, new_r = old.get("rerank") or {}, new.get("rerank") or {}
        if old_r.get("model") != new_r.get("model") or old_r.get("max_length") != new_r.get("max_length"):
            comps.reranker = None
        if _rerank_fields(old) != _rerank_fields(new):
            comps.rerank_texts = []
        return Retriever.load(cfg, components=comps)

    # ------------------------------------------------------------------ scoring
    def _first_stage(self, query: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Return (ranking_key, reported_score, components) for every article."""
        bm25_raw = self.c.bm25.scores(query)
        bm25_norm = self.c.bm25.normalize(bm25_raw)
        parts: dict[str, np.ndarray] = {"bm25": bm25_norm}
        if self.cfg["method"] == "bm25":
            return bm25_norm, bm25_norm, parts

        q = self.c.dense.encode_queries([query])[0]
        dense = np.clip(self.c.dense_kb_emb @ q, 0.0, 1.0).astype(float)
        parts["dense"] = dense
        if self.cfg["method"] == "dense":
            return dense, dense, parts

        h = self.cfg.get("hybrid", {}) or {}
        w = h.get("weights", {}) or {}
        w_bm25, w_dense = float(w.get("bm25", 1.0)), float(w.get("dense", 1.0))
        rrf = rrf_scores([ranks_from_scores(bm25_raw), ranks_from_scores(dense)], [w_bm25, w_dense], int(h.get("rrf_k", 60)))
        parts["rrf"] = rrf
        reported = (w_bm25 * bm25_norm + w_dense * dense) / max(w_bm25 + w_dense, 1e-9)
        return rrf, reported, parts

    def _intent_mask(self, intent: str | None) -> np.ndarray | None:
        """Boolean mask of articles with the given intent, or None if the filter is off."""
        if not intent or not self.cfg.get("use_intent_filter", False):
            return None
        f = self.cfg.get("intent_filter", {}) or {}
        if intent in set(f.get("skip_intents", ["other"])):
            return None
        mask = np.array([a.intent == intent for a in self.articles])
        if mask.sum() < int(f.get("min_candidates", 1)):
            return None
        return mask

    def _apply_intent(self, key: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        """Apply the intent prior to non-negative ranking keys (scores are not touched)."""
        if mask is None:
            return key
        f = self.cfg.get("intent_filter", {}) or {}
        if f.get("mode", "boost") == "filter":
            return key + np.where(mask, key.max() + 1.0, 0.0)  # in-intent first, others as fallback
        return key * np.where(mask, 1.0 + float(f.get("boost", 0.3)), 1.0)

    def score_all(self, query: str, intent: str | None = None) -> list[dict[str, Any]]:
        """Score every article and return them ranked, with all intermediate scores.

        Each item: ``{"idx", "kb_id", "title", "intent", "score", "rank_key", <component scores>}``.
        Useful for debugging and error analysis; :meth:`search` uses it internally.
        """
        key, reported, parts = self._first_stage(query)
        key, reported = key.astype(float).copy(), reported.astype(float).copy()
        mask = self._intent_mask(intent)
        # The intent prior is applied to the first stage too, so that it also decides which
        # articles get into the reranker's candidate pool.
        key = self._apply_intent(key, mask)

        rerank_cfg = self.cfg.get("rerank", {}) or {}
        if rerank_cfg.get("enabled") and self.c.reranker is not None:
            top_n = int(rerank_cfg.get("top_n", 20))
            cand = np.argsort(-key, kind="stable")[:top_n]
            probs = self.c.reranker.score(query, [self.c.rerank_texts[i] for i in cand])
            rr = np.zeros(len(self.articles), dtype=float)
            rr[cand] = probs
            parts["rerank"] = rr
            # Reranked candidates always stay above the rest (key >= 1 vs <= 0.5); articles that
            # were not reranked keep their first-stage order and get reported score 0.
            in_cand = np.zeros(len(key), dtype=bool)
            in_cand[cand] = True
            cand_key = self._apply_intent(1.0 + rr, mask)
            rest_key = key / (np.abs(key).max() + 1e-9) * 0.5
            key = np.where(in_cand, cand_key, rest_key)
            reported = np.where(in_cand, rr, 0.0)

        order = np.argsort(-key, kind="stable")
        items = []
        for i in order:
            a = self.articles[i]
            item = {
                "idx": int(i),
                "kb_id": a.kb_id,
                "title": a.title,
                "intent": a.intent,
                "score": float(np.clip(reported[i], 0.0, 1.0)),
                "rank_key": float(key[i]),
            }
            item.update({name: float(v[i]) for name, v in parts.items()})
            items.append(item)
        return items

    # ------------------------------------------------------------------ public API
    def search(self, query: str, intent: str | None = None, k: int = 5) -> list[ArticleHit]:
        """Top-k articles for a query. ``intent`` (optional) softly prefers that intent.

        Pass ``intent=None`` when the classifier is not confident: the filter is a prior,
        and a wrong intent can push the right article down.
        """
        if not query or not query.strip():
            return []
        k = k or self.top_k
        return [ArticleHit(kb_id=it["kb_id"], title=it["title"], score=round(it["score"], 6)) for it in self.score_all(query, intent)[:k]]

    def search_turn(
        self, text: str, context: list[Any] | None = None, intent: str | None = None, k: int | None = None
    ) -> list[ArticleHit]:
        """Like :meth:`search`, but builds the query from a client message and its context."""
        return self.search(build_query(text, context, self.cfg.get("query")), intent=intent, k=k or self.top_k)

    def predict(self, text: str, context: list[dict] | None = None, intent: str | None = None) -> dict[str, Any]:
        """Module interface from CLAUDE.md: ``{"query": str, "articles": [ArticleHit dicts]}``."""
        query = build_query(text, context, self.cfg.get("query"))
        hits = self.search(query, intent=intent, k=self.top_k)
        return {"query": query, "articles": [h.model_dump() for h in hits]}

    def get_article(self, kb_id: str) -> KBArticle | None:
        idx = self._id_to_idx.get(kb_id)
        return None if idx is None else self.articles[idx]

    @property
    def name(self) -> str:
        """Short method name used in metric file names, e.g. ``hybrid_intent_rerank``."""
        parts = [self.cfg["method"]]
        if self.cfg.get("use_intent_filter"):
            parts.append("intent")
        if (self.cfg.get("rerank") or {}).get("enabled"):
            parts.append("rerank")
        return "_".join(parts)
