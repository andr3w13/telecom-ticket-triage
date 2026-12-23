"""Совместная обработка одного обращения модулями P1-P5."""

from functools import cached_property
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from p1_data.доп_файлы_eda.preprocess import mask_pii
from p4_retrieval.search import KnowledgeSearch
from .draft import DraftGenerator
from .utils import ROOT, load_config


class Turn(BaseModel):
    speaker: Literal["client", "agent"]
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def clean(cls, value):
        text = " ".join(value.split())
        if not text:
            raise ValueError("Пустая реплика.")
        return mask_pii(text)


class Ticket(Turn):
    speaker: Literal["client"] = "client"
    text: str = Field(min_length=1, max_length=4000)
    context: list[Turn] = Field(default_factory=list, max_length=20)


def refusal(reason):
    """Возвращает уточняющий вопрос без неподтверждённых инструкций."""
    return {
        "status": "insufficient_context", "draft_answer": "", "citations": [],
        "grounded": False, "refusal_reason": reason,
        "clarification": "Which service is affected and what exactly happens when you try to use it?",
    }


class Pipeline:
    def __init__(self, mode="main", use_models=True, llm_cfg=None, gen_cfg=None, *, bm25=False):
        self.mode = mode
        self.use_models = use_models
        self.search = (
            KnowledgeSearch.from_main() if use_models and mode == "main" and not bm25 else KnowledgeSearch()
        )
        self.generator = DraftGenerator.from_config(llm_cfg=llm_cfg, gen_cfg=gen_cfg)
        self.limits = load_config("generation")["api"]

    @cached_property
    def classifier(self):
        from p2_classification.ticket_classifier import TicketClassifier

        return TicketClassifier(mode=self.mode, base_dir=ROOT.parent / "p2_classification", device="cpu")

    @cached_property
    def attributes(self):
        from p3_ner_attributes.ticket_attributes import TicketAttributes

        return TicketAttributes(ROOT.parent / "p3_ner_attributes")

    def answer(self, text, context, hits, prediction=None, attributes=None):
        """Передаёт генератору только статьи выше порога одной темы."""
        accepted = [h for h in hits if h["accepted"]]
        if not accepted:
            return refusal("Нет статьи с достаточной оценкой поиска.")
        top = accepted[0]
        if prediction and prediction.get("threshold_passed"):
            if prediction["intent"] != top["intent"]:
                return refusal("Тема классификатора расходится с первой статьёй.")
        elif any(h["intent"] != top["intent"] and h["score"] >= top["score"]
                 for h in accepted[1:]):
            return refusal("Несколько тем получили сопоставимые оценки.")
        candidates = [h for h in accepted if h["intent"] == top["intent"]]
        articles = [self.search.index.get_article(h["kb_id"]) for h in candidates]
        draft, trace = self.generator.generate_with_trace(
            text, context, articles, [h["score"] for h in candidates], attributes=attributes
        )
        if draft.refused:
            return refusal("Генератор отклонил ответ. Код " + str(trace["refusal_code"]))
        if (not draft.grounded or not draft.citations or trace["invalid_citations"]
                or not set(draft.citations).issubset(trace["kb_ids"])
                or trace["n_claims"] <= trace["n_unsupported"]):
            return refusal("Нет инструкции с подтверждённой ссылкой на статью.")
        if re.search(r"\b(?:I|we)(?:'ve| have| already)? (?:issued|refunded|credited|"
                     r"charged|blocked|cancelled|activated|changed|reset)\b", draft.text, re.I):
            return refusal("В тексте заявлено о выполнении неподтверждённой операции.")
        return {
            "status": "ok", "draft_answer": draft.text, "citations": draft.citations,
            "grounded": True, "refusal_reason": None, "clarification": None,
        }

    def run(self, text, context=None):
        """Маскирует данные, определяет маршрут, подбирает статьи и готовит черновик."""
        ticket = Ticket(text=text, context=[] if context is None else context)
        text = ticket.text
        context = [turn.model_dump() for turn in ticket.context]
        result = {
            "text": text, "context": context, "intent": None, "sub_intent": None,
            "sentiment": None, "urgency": None, "entities": [], "route": None,
            "requires_review": True, "warnings": [], "generator": self.generator.llm.name,
        }
        prediction = None
        if self.use_models:
            try:
                prediction = self.classifier.predict(text, context=context)
                result.update(classification=prediction, intent=prediction["intent"],
                              sub_intent=prediction["sub_intent"].split("/")[-1])
                attrs = self.attributes.predict(text, prediction, context=context)
                result.update(attrs)
                result.update(sentiment=attrs["sentiment"]["label"], urgency=attrs["effective_urgency"],
                              attributes={key: attrs[key] for key in ("sentiment", "urgency")})
            except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                stage = "P2" if prediction is None else "P3"
                result["warnings"].append(f"{stage} недоступен ({type(exc).__name__}). Проверьте веса и зависимости.")
        else:
            result["warnings"].append("Режим P4 и P5. Классификация и маршрутизация отключены.")
        intent = result["intent"]
        hint = None
        if prediction and (prediction.get("confidence") or 0) >= 0.5 and intent not in {"other", "unknown"}:
            hint = intent
        found = self.search.search(text, context, intent=hint)
        result.update(found)
        hints = {k: result[k] for k in ("intent", "sub_intent", "sentiment", "urgency") if result[k]}
        letters = [c for c in text if c.isalpha()]
        latin = sum(c.isascii() for c in letters) / max(len(letters), 1)
        if latin < self.limits["min_latin_ratio"]:
            answer = refusal("База знаний поддерживает обращения на английском языке.")
        else:
            answer = self.answer(text, context, found["retrieved_articles"], prediction, hints)
        result.update(answer)
        if result["status"] != "ok" or result["warnings"]:
            result["requires_review"] = True
        return result
