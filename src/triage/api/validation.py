"""Input validation for the API and the demo UI (no web framework imports)."""

from __future__ import annotations

import re
from typing import Any

DEFAULT_LIMITS: dict[str, Any] = {
    "max_text_chars": 4000,
    "max_context_turns": 20,
    "max_turn_chars": 2000,
    "min_latin_ratio": 0.8,
    "allowed_speakers": ["agent", "client"],
}

# Frequent English function words. A long message with none of them is
# very likely not English (e.g. Spanish/German written in Latin script).
_ENGLISH_HINTS = frozenset(
    """
    the is are was were be been am my i you your we our it its this that to and of for in on at
    with have has had not can cannot can't don't doesn't didn't won't do does did what why how when
    since from but or if there please help phone just will would get got any
    """.split()
)  # ambiguous words like "no", "a", "me" (Spanish/Italian too) are left out on purpose
_WORD_RE = re.compile(r"[a-zA-Z']+")


class InputError(ValueError):
    """Invalid user input. ``code`` is machine-readable, ``message`` is for humans."""

    def __init__(self, code: str, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def is_probably_english(text: str, min_latin_ratio: float = 0.8) -> bool:
    """Cheap language check: mostly Latin letters and (for long texts) some English function words."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    latin = sum(1 for c in letters if c.isascii()) / len(letters)
    if latin < min_latin_ratio:
        return False
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if len(words) >= 6 and not any(w in _ENGLISH_HINTS for w in words):
        return False
    return True


def validate_text(text: str, limits: dict | None = None) -> str:
    """Return the stripped message or raise :class:`InputError`."""
    limits = {**DEFAULT_LIMITS, **(limits or {})}
    text = (text or "").strip()
    if not text:
        raise InputError("empty_message", "Message is empty.")
    if len(text) > limits["max_text_chars"]:
        raise InputError(
            "message_too_long",
            f"Message is {len(text)} characters long, the limit is {limits['max_text_chars']}.",
            status_code=413,
        )
    if not any(c.isalpha() for c in text):
        raise InputError("no_text_content", "Message contains no words.")
    if not is_probably_english(text, limits["min_latin_ratio"]):
        raise InputError("non_english", "Only English messages are supported.")
    return text


def validate_context(context: list[dict], limits: dict | None = None) -> list[dict]:
    """Check speakers and lengths; keep only the last ``max_context_turns`` turns."""
    limits = {**DEFAULT_LIMITS, **(limits or {})}
    allowed = set(limits["allowed_speakers"])
    cleaned = []
    for i, turn in enumerate(context or []):
        speaker = str(turn.get("speaker", "")).strip().lower()
        text = str(turn.get("text", "")).strip()
        if speaker not in allowed:
            raise InputError("invalid_context", f"Turn {i}: speaker must be one of {sorted(allowed)}.")
        if len(text) > limits["max_turn_chars"]:
            raise InputError(
                "context_too_long", f"Turn {i} is longer than {limits['max_turn_chars']} characters.", 413
            )
        if text:
            cleaned.append({"speaker": speaker, "text": text})
    return cleaned[-limits["max_context_turns"]:]
