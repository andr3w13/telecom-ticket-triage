"""BM25 index over KB articles (CPU, no GPU needed)."""

from __future__ import annotations

from typing import Any

import numpy as np
from p4_retrieval.okapi import BM25Okapi

from p4_retrieval.text import article_to_text, tokenize
from p4_retrieval.schemas import KBArticle


class BM25Index:
    """Okapi BM25 over article texts built with ``index_fields`` weights.

    ``scores()`` returns raw BM25 scores; ``normalize()`` maps them to [0, 1) with the
    saturating transform ``s / (s + k)``. Unlike min-max normalization it does not depend
    on the other documents in the result list, so a threshold on it is meaningful.
    """

    def __init__(self, articles: list[KBArticle], cfg: dict[str, Any], index_fields: dict[str, float]):
        self.cfg = cfg
        self.stem = bool(cfg.get("stem", True))
        self.norm_k = float(cfg.get("score_norm_k", 12.0))
        corpus = [tokenize(article_to_text(a, index_fields, repeat=True), stem=self.stem) for a in articles]
        self.bm25 = BM25Okapi(corpus, k1=float(cfg.get("k1", 1.2)), b=float(cfg.get("b", 0.75)))

    def scores(self, query: str) -> np.ndarray:
        """Raw BM25 scores for every article (same order as the KB)."""
        tokens = tokenize(query, stem=self.stem)
        if not tokens:
            return np.zeros(self.bm25.corpus_size, dtype=float)
        return np.asarray(self.bm25.get_scores(tokens), dtype=float)

    def normalize(self, raw: np.ndarray) -> np.ndarray:
        """Map raw BM25 scores to [0, 1): ``s / (s + k)`` (negative scores -> 0)."""
        raw = np.clip(raw, 0.0, None)
        return raw / (raw + self.norm_k)
