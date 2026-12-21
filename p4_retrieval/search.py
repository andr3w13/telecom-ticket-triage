"""Поиск статей и принятие решения о достаточности контекста."""

from .retriever import Retriever
from .text import build_query
from .utils import load_config


class KnowledgeSearch:
    def __init__(self, config=None):
        cfg = config or load_config("retrieval")
        if cfg.get("refusal_score_threshold") is None:
            raise ValueError("Сначала рассчитайте порог командой python -m p4_retrieval")
        self.threshold = float(cfg["refusal_score_threshold"])
        self.index = Retriever.load(cfg)
        if self.index.cfg["method"] != cfg["method"]:
            raise ValueError("Для резервного метода требуется отдельная калибровка.")

    @classmethod
    def from_main(cls):
        """Загружает рабочие параметры гибридного поиска основной ветки."""
        cfg = load_config("retrieval")
        params = cfg["main"]
        cfg["method"] = params["method"]
        cfg["intent_filter"]["boost"] = params["boost"]
        cfg["refusal_score_threshold"] = params["refusal_score_threshold"]
        cfg["fallback_to_bm25"] = False
        return cls(cfg)

    def search(self, text, context=None, intent=None, k=None):
        """Возвращает статьи для оператора, включая слабые совпадения при отказе."""
        cfg = self.index.cfg
        query = build_query(text, context, cfg.get("query"))
        limit = self.index.top_k if k is None else k
        if not 1 <= limit <= len(self.index.articles):
            raise ValueError("Недопустимое количество статей.")
        ranked = self.index.score_all(query, intent) if query.strip() else []
        articles = []
        for item in ranked[:limit]:
            article = self.index.get_article(item["kb_id"])
            if item["score"] <= 0:
                continue
            articles.append({
                **article.model_dump(),
                "text": "\n".join(article.steps),
                "score": item["score"],
                "accepted": item["score"] >= self.threshold,
            })
        best = max((hit["score"] for hit in articles), default=0.0)
        return {
            "status": "ok" if articles and best >= self.threshold else "insufficient_context",
            "best_score": best,
            "threshold": self.threshold,
            "retrieved_articles": articles,
        }
