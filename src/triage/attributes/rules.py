"""Rule components for sentiment / urgency (config: ``configs/attribute_rules.yaml``).

- ``UrgencyRules``: high-precision urgency signals (theft, fraud, total outage,
  emergency, repeat contact, large disputed amount) used to *raise* the level
  predicted by a model;
- ``RuleSentiment`` / ``RuleUrgency``: keyword fallbacks used when no trained
  model is available (demo before Colab training).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from triage.ner.data import resolve_path

DEFAULT_RULES = "configs/attribute_rules.yaml"
LEVELS = ["low", "medium", "high", "critical"]

_MONEY_RE = re.compile(
    r"[$€£]\s?(\d[\d,]*(?:\.\d+)?)|\b(\d[\d,]*(?:\.\d+)?)\s?(?:dollars?|bucks|usd|euros?|eur|pounds?)\b",
    re.IGNORECASE,
)


def load_rules(path: str | Path = DEFAULT_RULES) -> dict:
    with resolve_path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _compile(patterns: list[str] | None) -> list[re.Pattern]:
    return [re.compile(p, re.IGNORECASE) for p in patterns or []]


def money_amounts(text: str) -> list[float]:
    """All money amounts mentioned in the text ("$1,200.50" -> 1200.5)."""
    out = []
    for m in _MONEY_RE.finditer(text):
        raw = (m.group(1) or m.group(2)).replace(",", "")
        try:
            out.append(float(raw))
        except ValueError:
            continue
    return out


def level_index(level: str, levels: list[str] = LEVELS) -> int:
    return levels.index(level) if level in levels else 0


def max_level(a: str, b: str, levels: list[str] = LEVELS) -> str:
    return a if level_index(a, levels) >= level_index(b, levels) else b


@dataclass
class SignalHit:
    name: str
    level: str


@dataclass
class UrgencySignal:
    name: str
    level: str
    patterns: list[re.Pattern] = field(default_factory=list)
    level_if_negative: str | None = None
    amount_threshold: float | None = None
    require_context: re.Pattern | None = None

    def match(self, text: str, sentiment: str | None) -> SignalHit | None:
        if self.amount_threshold is not None:
            if not any(a >= self.amount_threshold for a in money_amounts(text)):
                return None
            if self.require_context is not None and not self.require_context.search(text):
                return None
        elif not any(p.search(text) for p in self.patterns):
            return None
        level = self.level
        if self.level_if_negative and sentiment == "negative":
            level = self.level_if_negative
        return SignalHit(self.name, level)


class UrgencyRules:
    """Detects urgency signals and applies them on top of a model prediction."""

    def __init__(self, rules: dict) -> None:
        self.levels: list[str] = rules.get("levels", LEVELS)
        self.signals: list[UrgencySignal] = []
        for s in rules.get("urgency_signals") or []:
            ctx = s.get("require_context")
            self.signals.append(UrgencySignal(
                name=s["name"],
                level=s["level"],
                patterns=_compile(s.get("patterns")),
                level_if_negative=s.get("level_if_negative"),
                amount_threshold=s.get("amount_threshold"),
                require_context=re.compile(ctx, re.IGNORECASE) if ctx else None,
            ))

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_RULES) -> "UrgencyRules":
        return cls(load_rules(path))

    def detect(self, text: str, sentiment: str | None = None) -> list[SignalHit]:
        """All signals that fire on ``text`` (sentiment is used by repeat_contact)."""
        hits = []
        for signal in self.signals:
            hit = signal.match(text, sentiment)
            if hit:
                hits.append(hit)
        return hits

    def apply(
        self, text: str, level: str, sentiment: str | None = None, mode: str = "raise"
    ) -> tuple[str, list[SignalHit]]:
        """Return (final level, fired signals).

        ``raise``: final = max(model level, strongest signal) — rules never lower urgency.
        ``override``: final = strongest signal if any fired, else the model level.
        """
        hits = self.detect(text, sentiment)
        if not hits:
            return level, []
        strongest = hits[0].level
        for h in hits[1:]:
            strongest = max_level(strongest, h.level, self.levels)
        if mode == "override":
            return strongest, hits
        return max_level(level, strongest, self.levels), hits


class RuleSentiment:
    """Lexicon fallback: count negative vs positive emotion markers."""

    def __init__(self, rules: dict) -> None:
        lex = rules.get("sentiment_lexicon") or {}
        self.negative = _compile(lex.get("negative"))
        self.positive = _compile(lex.get("positive"))

    def predict(self, text: str) -> dict:
        neg = sum(len(p.findall(text)) for p in self.negative)
        pos = sum(len(p.findall(text)) for p in self.positive)
        diff = pos - neg
        if diff == 0:
            return {"label": "neutral", "confidence": 0.5}
        label = "positive" if diff > 0 else "negative"
        return {"label": label, "confidence": round(min(0.9, 0.55 + 0.1 * abs(diff)), 3)}


class RuleUrgency:
    """Keyword fallback for urgency: max(signals, high/medium keywords, default)."""

    def __init__(self, rules: dict) -> None:
        fb = rules.get("urgency_fallback") or {}
        self.levels: list[str] = rules.get("levels", LEVELS)
        self.default: str = fb.get("default", "low")
        self.high = _compile(fb.get("high"))
        self.medium = _compile(fb.get("medium"))
        self.signals = UrgencyRules(rules)

    def predict(self, text: str, sentiment: str | None = None) -> dict:
        level = self.default
        if any(p.search(text) for p in self.medium):
            level = max_level(level, "medium", self.levels)
        if any(p.search(text) for p in self.high):
            level = max_level(level, "high", self.levels)
        level, _ = self.signals.apply(text, level, sentiment)
        return {"label": level, "confidence": 0.5}
