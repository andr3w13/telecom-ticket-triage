"""End-to-end pipeline assembling TriageResult. Owner: P1 (integration).

Each component is loaded independently. If one cannot be loaded (no trained
weights yet, optional dependency missing), the pipeline uses a lighter fallback
and records the reason in ``self.status``, so the API and demo never crash:

- classification -> keyword pre-labeler (confidence 0.0)
- attributes / NER -> rule backends (handled inside the modules)
- retrieval -> no articles
- generation -> refused draft with a reason
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

from triage.data.prelabel import prelabel
from triage.data.preprocess import mask_pii
from triage.routing import Router
from triage.schemas import Draft, Entity, KBArticle, Prediction, TriageResult
from triage.utils import ROOT, load_config

log = logging.getLogger(__name__)

# Retrieval uses the predicted intent as a soft prior only when the classifier is confident.
INTENT_FILTER_MIN_CONFIDENCE = 0.5
NO_INTENT_LABELS = {"other", "unknown"}


def _abs(path: str) -> str:
    p = Path(path)
    return str(p if p.is_absolute() else ROOT / p)


def _pred(d: dict[str, Any]) -> Prediction:
    return Prediction(label=str(d["label"]), confidence=float(d.get("confidence", 0.0)))


@contextmanager
def _timer(timings: dict[str, float], name: str) -> Iterator[None]:
    t0 = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = round((time.perf_counter() - t0) * 1000, 2)


class TriagePipeline:
    def __init__(self) -> None:
        self.status: dict[str, str] = {}
        self.router = Router()
        self.classifier = self._load("classification", self._load_classifier)
        self.attributes = self._load("attributes", self._load_attributes)
        self.ner = self._load("ner", self._load_ner)
        retrieval_cfg = load_config("retrieval")
        self.retriever = self._load("retrieval", lambda: self._load_retriever(retrieval_cfg))
        self.kb: dict[str, KBArticle] = self._load("kb", lambda: self._load_kb(retrieval_cfg)) or {}
        self.generator = self._load("generation", self._load_generator)

    # ---------- loading ----------
    def _load(self, name: str, loader: Callable[[], Any]) -> Any:
        try:
            component = loader()
            self.status[name] = "ok"
            return component
        except Exception as exc:  # any failure must not break the API/demo
            log.warning("Component %s unavailable, using fallback: %s", name, exc)
            self.status[name] = f"fallback ({type(exc).__name__}: {exc})"
            return None

    @staticmethod
    def _load_classifier() -> Any:
        from triage.classification.predictor import ClassificationModule

        cfg = load_config("models/classification")
        for key in ("intent_model_dir", "sub_intent_model_dir"):
            if cfg.get(key):
                cfg[key] = _abs(cfg[key])
        return ClassificationModule.load(cfg)

    @staticmethod
    def _load_attributes() -> Any:
        from triage.attributes import AttributesPredictor

        return AttributesPredictor.load(load_config("models/attributes"))

    @staticmethod
    def _load_ner() -> Any:
        from triage.ner import NERTagger

        return NERTagger.load(load_config("models/ner"))

    @staticmethod
    def _load_retriever(cfg: dict[str, Any]) -> Any:
        from triage.retrieval import Retriever

        return Retriever.load(cfg)

    @staticmethod
    def _load_kb(cfg: dict[str, Any]) -> dict[str, KBArticle]:
        from triage.retrieval import load_kb

        return {a.kb_id: a for a in load_kb(cfg.get("kb_path", "kb/kb.jsonl"))}

    @staticmethod
    def _load_generator() -> Any:
        from triage.generation.draft import DraftGenerator

        return DraftGenerator.from_config()

    # ---------- steps ----------
    def _classify(self, text: str, context: list[dict]) -> tuple[Prediction, Prediction]:
        if self.classifier is not None:
            out = self.classifier.predict(text, context)
            return _pred(out["intent"]), _pred(out["sub_intent"])
        guess = prelabel(text)  # keyword rules: only when no trained model is available
        if guess is None:
            # "unknown" = no model and no keyword match; "other" would mean "not a support request"
            return Prediction(label="unknown", confidence=0.0), Prediction(label="unknown", confidence=0.0)
        return Prediction(label=guess[0], confidence=0.0), Prediction(label=guess[1], confidence=0.0)

    def _attributes(self, text: str, context: list[dict]) -> tuple[Prediction, Prediction]:
        out = self.attributes.predict(text, context) if self.attributes is not None else {}
        sentiment = _pred(out.get("sentiment", {"label": "neutral", "confidence": 0.0}))
        urgency = _pred(out.get("urgency", {"label": "medium", "confidence": 0.0}))
        return sentiment, urgency

    def _entities(self, text: str) -> list[Entity]:
        return self.ner.predict(text) if self.ner is not None else []

    def _draft(self, text: str, context: list[dict], hits: list, intent: Prediction) -> Draft:
        if self.generator is None:
            return Draft(refused=True, refusal_reason="llm_unavailable: generator not loaded. Recommend escalation to L2 support.")
        found = [h for h in hits if h.kb_id in self.kb]
        articles = [self.kb[h.kb_id] for h in found]
        try:
            return self.generator.generate(text, context, articles, [h.score for h in found], intent=intent)
        except Exception as exc:
            log.exception("Draft generation failed")
            return Draft(refused=True, refusal_reason=f"generation_error: {type(exc).__name__}. Recommend escalation to L2 support.")

    # ---------- main ----------
    def run(self, text: str, context: list[dict] | None = None) -> TriageResult:
        if not text or not text.strip():
            raise ValueError("Empty message")
        timings: dict[str, float] = {}
        t_start = time.perf_counter()

        # Models were trained on PII-masked text, so mask before inference.
        # NER runs on the original text so entity offsets match what the user typed.
        clean = mask_pii(text)
        clean_ctx = [{**turn, "text": mask_pii(str(turn.get("text", "")))} for turn in (context or [])]

        with _timer(timings, "classification"):
            intent, sub_intent = self._classify(clean, clean_ctx)
        with _timer(timings, "attributes"):
            sentiment, urgency = self._attributes(clean, clean_ctx)
        urgency = Prediction(label=self.router.adjust_urgency(intent.label, urgency.label), confidence=urgency.confidence)
        with _timer(timings, "ner"):
            entities = self._entities(text)
        route = self.router.route(
            intent.label, urgency.label, sentiment=sentiment.label, sentiment_confidence=sentiment.confidence
        )

        with _timer(timings, "retrieval"):
            hits = []
            if self.retriever is not None:
                use_intent = (
                    intent.label
                    if intent.confidence >= INTENT_FILTER_MIN_CONFIDENCE and intent.label not in NO_INTENT_LABELS
                    else None
                )
                hits = self.retriever.search_turn(clean, clean_ctx, intent=use_intent)
        with _timer(timings, "generation"):
            draft = self._draft(clean, clean_ctx, hits, intent)

        timings["total"] = round((time.perf_counter() - t_start) * 1000, 2)
        return TriageResult(
            intent=intent,
            sub_intent=sub_intent,
            sentiment=sentiment,
            urgency=urgency,
            entities=entities,
            route=route,
            articles=hits,
            draft=draft,
            latency_ms=timings,
        )
