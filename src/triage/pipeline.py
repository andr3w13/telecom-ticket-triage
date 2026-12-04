"""End-to-end pipeline assembling TriageResult. Owner: P1 (integration).

Сейчас все компоненты — заглушки (CP0). Реальные модели подключаются на CP2.
"""

from __future__ import annotations

import time

from triage.routing import Router
from triage.schemas import ArticleHit, Draft, Prediction, TriageResult


class TriagePipeline:
    def __init__(self) -> None:
        self.router = Router()
        # TODO(P2): classification, TODO(P3): attributes + ner,
        # TODO(P4): retrieval, TODO(P5): generation

    def run(self, text: str, context: list[dict] | None = None) -> TriageResult:
        if not text or not text.strip():
            raise ValueError("Empty message")
        t0 = time.perf_counter()

        # --- mock predictions (replace with real modules) ---
        intent = Prediction(label="mobile_data", confidence=0.0)
        sub_intent = Prediction(label="slow_speed", confidence=0.0)
        sentiment = Prediction(label="neutral", confidence=0.0)
        urgency = Prediction(label="medium", confidence=0.0)
        route = self.router.route(intent.label, urgency.label)
        articles = [ArticleHit(kb_id="KB-000", title="Mock article", score=0.0)]
        draft = Draft(refused=True, refusal_reason="mock: generation not implemented")

        return TriageResult(
            intent=intent,
            sub_intent=sub_intent,
            sentiment=sentiment,
            urgency=urgency,
            entities=[],
            route=route,
            articles=articles,
            draft=draft,
            latency_ms={"total": (time.perf_counter() - t0) * 1000},
        )
