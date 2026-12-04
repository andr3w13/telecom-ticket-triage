"""Rule-based NER baseline: regular expressions + gazetteers.

All resources live in ``configs/ner_gazetteers.yaml`` so that non-programmers
can extend the dictionaries without touching code.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from triage.ner.data import resolve_path
from triage.schemas import Entity

DEFAULT_GAZETTEERS = "configs/ner_gazetteers.yaml"


def _phrase_to_regex(phrase: str) -> str:
    """Turn a dictionary phrase into a tolerant regex fragment.

    Spaces match any run of spaces/hyphens and hyphens are optional,
    so "wi fi" matches "wi-fi", "wifi" is a separate entry.
    """
    parts = re.split(r"[\s-]+", phrase.strip())
    return r"[\s-]*".join(re.escape(p) for p in parts if p)


def _compile_phrases(phrases: list[str]) -> re.Pattern | None:
    phrases = sorted({p.strip().lower() for p in phrases if p and p.strip()}, key=len, reverse=True)
    if not phrases:
        return None
    body = "|".join(_phrase_to_regex(p) for p in phrases)
    return re.compile(rf"(?<!\w)(?:{body})(?!\w)", re.IGNORECASE)


class RuleNER:
    """Regex + gazetteer entity extractor.

    Conflict resolution: longer span wins; on equal length the type listed
    earlier in ``label_priority`` wins. Candidates fully inside an
    ``exclude_phrases`` match (e.g. "phone number") are dropped.
    """

    def __init__(self, resources: dict) -> None:
        self.label_priority: list[str] = resources.get("label_priority", [])
        self.matchers: list[tuple[str, re.Pattern]] = []
        for label, phrases in (resources.get("gazetteers") or {}).items():
            pattern = _compile_phrases(phrases or [])
            if pattern is not None:
                self.matchers.append((label, pattern))
        for label, regexes in (resources.get("patterns") or {}).items():
            for rx in regexes or []:
                self.matchers.append((label, re.compile(rx, re.IGNORECASE)))
        self.exclude = _compile_phrases(resources.get("exclude_phrases") or [])

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_GAZETTEERS) -> "RuleNER":
        with resolve_path(path).open(encoding="utf-8") as f:
            return cls(yaml.safe_load(f) or {})

    def _priority(self, label: str) -> int:
        try:
            return self.label_priority.index(label)
        except ValueError:
            return len(self.label_priority)

    def predict(self, text: str) -> list[Entity]:
        if not text:
            return []
        excluded = [(m.start(), m.end()) for m in self.exclude.finditer(text)] if self.exclude else []

        candidates: list[tuple[int, int, str]] = []
        for label, pattern in self.matchers:
            for m in pattern.finditer(text):
                start, end = m.start(), m.end()
                # strip whitespace captured at the edges by optional groups
                while start < end and text[start].isspace():
                    start += 1
                while end > start and text[end - 1].isspace():
                    end -= 1
                if end <= start:
                    continue
                if any(es <= start and end <= ee for es, ee in excluded):
                    continue
                candidates.append((start, end, label))

        # longest first, then label priority, then leftmost
        candidates.sort(key=lambda c: (-(c[1] - c[0]), self._priority(c[2]), c[0]))
        chosen: list[tuple[int, int, str]] = []
        for start, end, label in candidates:
            if all(end <= s or start >= e for s, e, _ in chosen):
                chosen.append((start, end, label))
        chosen.sort()
        return [Entity(label=label, text=text[s:e], start=s, end=e) for s, e, label in chosen]
