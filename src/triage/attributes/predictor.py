"""``AttributesPredictor`` — sentiment + urgency for one client message.

Usage::

    from triage.attributes import AttributesPredictor
    from triage.utils import load_config

    pred = AttributesPredictor.load(load_config("models/attributes"))
    pred.predict("my phone was stolen, block my sim!", context=None)
    # {"sentiment": {"label": "negative", "confidence": 0.8},
    #  "urgency":   {"label": "critical", "confidence": 0.9},
    #  "urgency_signals": ["theft_or_loss", "urgent_request"]}

Per head the backend is ``rules`` | ``tfidf`` | ``transformer``. Urgency rules
(``urgency_rules.enabled``) raise the model's urgency when a high-precision
signal fires (theft, fraud, total outage, repeat contact, ...).
"""

from __future__ import annotations

import logging
from typing import Any

from triage.attributes.baseline import TfidfAttributeModel
from triage.attributes.rules import DEFAULT_RULES, RuleSentiment, RuleUrgency, UrgencyRules, load_rules
from triage.ner.data import resolve_path

logger = logging.getLogger(__name__)

BACKENDS = ("rules", "tfidf", "transformer")


class _RuleHead:
    """Adapter giving the rule fallbacks the same predict(text, context) API."""

    def __init__(self, impl) -> None:
        self.impl = impl

    def predict(self, text: str, context: list[dict] | None = None, **kwargs) -> dict:
        return self.impl.predict(text, **kwargs)


def _load_head(task: str, head_cfg: dict, rules: dict, fallback: bool):
    """Load one head (sentiment or urgency). Returns (backend_name, head)."""
    backend = head_cfg.get("backend", "rules")
    if backend not in BACKENDS:
        raise ValueError(f"Unknown {task} backend {backend!r}; expected one of {BACKENDS}")
    rule_head = _RuleHead(RuleSentiment(rules) if task == "sentiment" else RuleUrgency(rules))
    if backend == "rules":
        return "rules", rule_head
    model_dir = resolve_path(head_cfg.get("model_dir", f"models/attributes/{task}"))
    try:
        if not model_dir.exists():
            raise FileNotFoundError(f"No trained {task} model in {model_dir}")
        if backend == "tfidf":
            return "tfidf", TfidfAttributeModel.load(model_dir)
        # transformer: P2's universal text classifier (lazy import, needs torch)
        from triage.classification.predictor import TextClassifier

        return "transformer", TextClassifier.load(str(model_dir))
    except (ImportError, OSError, FileNotFoundError) as exc:
        if not fallback:
            raise
        # transformer without torch/weights -> TF-IDF head (if configured) is much better than rules
        tfidf_dir = head_cfg.get("fallback_tfidf_dir")
        if backend == "transformer" and tfidf_dir and resolve_path(tfidf_dir).exists():
            logger.warning("%s backend 'transformer' unavailable (%s); falling back to tfidf", task, exc)
            return "tfidf", TfidfAttributeModel.load(resolve_path(tfidf_dir))
        logger.warning("%s backend %r unavailable (%s); falling back to rules", task, backend, exc)
        return "rules", rule_head


class AttributesPredictor:
    def __init__(self, sentiment_head, urgency_head, urgency_rules: UrgencyRules | None,
                 rules_cfg: dict, backends: dict[str, str]) -> None:
        self.sentiment_head = sentiment_head
        self.urgency_head = urgency_head
        self.urgency_rules = urgency_rules  # None -> rules disabled
        self.rules_cfg = rules_cfg
        self.backends = backends

    @classmethod
    def load(cls, cfg: dict | None = None) -> "AttributesPredictor":
        cfg = cfg or {}
        rules = load_rules(cfg.get("rules_path", DEFAULT_RULES))
        fallback = bool(cfg.get("fallback_to_rules", True))
        s_name, s_head = _load_head("sentiment", cfg.get("sentiment") or {}, rules, fallback)
        u_name, u_head = _load_head("urgency", cfg.get("urgency") or {}, rules, fallback)
        rules_cfg = dict(cfg.get("urgency_rules") or {"enabled": True})
        # The rules fallback already applies the signals itself.
        enabled = bool(rules_cfg.get("enabled", True)) and u_name != "rules"
        return cls(s_head, u_head, UrgencyRules(rules) if enabled else None, rules_cfg,
                   {"sentiment": s_name, "urgency": u_name})

    def predict(self, text: str, context: list[dict] | None = None) -> dict[str, Any]:
        """Sentiment and urgency of the client message (context = previous turns)."""
        context = context or []
        sentiment = self.sentiment_head.predict(text, context)
        if self.backends["urgency"] == "rules":
            urgency = self.urgency_head.predict(text, context, sentiment=sentiment["label"])
        else:
            urgency = self.urgency_head.predict(text, context)
        sentiment = {"label": sentiment["label"], "confidence": float(sentiment["confidence"])}
        urgency = {"label": urgency["label"], "confidence": float(urgency["confidence"])}

        signals: list[str] = []
        if self.backends["urgency"] == "rules":  # signals already applied inside the fallback
            signals = [h.name for h in self.urgency_head.impl.signals.detect(text, sentiment["label"])]
        elif self.urgency_rules is not None:
            scan = text
            if self.rules_cfg.get("scan_context", False):
                client_turns = [t.get("text", "") for t in context if t.get("speaker") == "client"]
                scan = " ".join(client_turns + [text])
            level, hits = self.urgency_rules.apply(
                scan, urgency["label"], sentiment["label"], mode=self.rules_cfg.get("mode", "raise")
            )
            signals = [h.name for h in hits]
            if level != urgency["label"]:
                urgency = {"label": level, "confidence": float(self.rules_cfg.get("confidence", 0.9))}
        return {"sentiment": sentiment, "urgency": urgency, "urgency_signals": signals}
