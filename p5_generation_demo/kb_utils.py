"""KB helpers for generation eval and the demo.

The real KB loader and retriever belong to P4 (``p4_retrieval``). Until
they exist, generation eval uses :func:`load_kb_articles` and the tiny
:class:`SimpleBM25` below (rank-bm25, CPU). Both prefer P4's code when present.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from p5_generation_demo.prompts import article_text
from p5_generation_demo.text import content_token_list
from p4_retrieval.schemas import ArticleHit, KBArticle
from p5_generation_demo.utils import ROOT

logger = logging.getLogger(__name__)
_tokens = content_token_list


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_kb_articles(path: str | Path) -> list[KBArticle]:
    """Load KB articles from a jsonl file (P4's ``load_kb`` if available)."""
    path = resolve_path(path)
    try:
        from p4_retrieval.kb import load_kb  # P4

        return list(load_kb(path))
    except ImportError:
        pass
    articles = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                articles.append(KBArticle(**json.loads(line)))
    return articles


class SimpleBM25:
    """Minimal BM25 over KB articles. Only for generation eval / offline demo."""

    def __init__(self, articles: list[KBArticle]) -> None:
        from p4_retrieval.okapi import BM25Okapi

        self.articles = articles
        self._bm25 = BM25Okapi([_tokens(article_text(a)) for a in articles])

    def search(self, query: str, intent: str | None = None, k: int = 5) -> list[ArticleHit]:
        scores = self._bm25.get_scores(_tokens(query))
        ranked = sorted(zip(self.articles, scores), key=lambda x: -x[1])
        hits = [
            ArticleHit(kb_id=a.kb_id, title=a.title, score=float(s))
            for a, s in ranked
            if s > 0 and (intent is None or a.intent == intent)
        ]
        return hits[:k]


def build_retriever(kind: str, kb_path: str | Path, articles: list[KBArticle]):
    """Return an object with ``.search(query, intent=None, k=5) -> list[ArticleHit]``."""
    if kind == "p4":
        try:
            from p4_retrieval import Retriever  # P4
            from p4_retrieval.utils import load_config

            cfg = {**load_config("retrieval"), "kb_path": str(kb_path)}
            return Retriever.load(cfg)
        except (ImportError, AttributeError) as e:
            logger.warning("P4 Retriever not available (%s), using SimpleBM25", e)
    return SimpleBM25(articles)
