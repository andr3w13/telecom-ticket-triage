"""Turn a client message (+ dialogue context) into a single model input string.

This is the ONE shared way to build classifier inputs. It is also used by
P3 (sentiment/urgency) and P4 (retrieval queries), so keep the behaviour stable.

Format with context (chronological order, the current message is always last):

    agent: Thanks for calling Union Mobile, how can I help?
    client: hi, it's about my phone
    [MSG] my internet has been super slow since monday

The current message is placed LAST on purpose: transformer tokenizers are
configured with ``truncation_side="left"``, so when the input is too long the
oldest context is cut first and the client message is kept.

PII masking is done upstream by P1 during preprocessing; it is not repeated here.
"""

from __future__ import annotations

from typing import Any

MESSAGE_MARKER = "[MSG]"
DEFAULT_MAX_TURN_CHARS = 300


def _turn_field(turn: Any, field: str) -> str:
    """Read ``speaker``/``text`` from a dict or an object (e.g. pydantic ``Turn``)."""
    if isinstance(turn, dict):
        value = turn.get(field, "")
    else:
        value = getattr(turn, field, "")
    return str(value or "")


def _normalize(text: str) -> str:
    """Collapse whitespace and newlines into single spaces."""
    return " ".join(str(text).split())


def build_input(
    text: str,
    context: list[dict] | None,
    use_context: bool = True,
    max_context_turns: int = 3,
    max_turn_chars: int = DEFAULT_MAX_TURN_CHARS,
) -> str:
    """Build the classifier input string from a message and its preceding turns.

    Args:
        text: current client message.
        context: previous turns, oldest first, each ``{"speaker": ..., "text": ...}``.
        use_context: if False, only the normalized message is returned (no marker).
        max_context_turns: how many most recent context turns to keep.
        max_turn_chars: each context turn is cut to its last ``max_turn_chars``
            characters (the end of an agent turn usually holds the question
            the client is answering).

    Returns:
        A single string. Without context (or with ``use_context=False``) it is
        just the message; with ``use_context=True`` the message is prefixed by
        ``[MSG]`` even if the context is empty, so train and inference inputs
        look the same.
    """
    message = _normalize(text)
    if not use_context:
        return message

    lines: list[str] = []
    turns = list(context or [])
    if max_context_turns > 0:
        turns = turns[-max_context_turns:]
    else:
        turns = []
    for turn in turns:
        turn_text = _normalize(_turn_field(turn, "text"))
        if not turn_text:
            continue
        if max_turn_chars and len(turn_text) > max_turn_chars:
            turn_text = turn_text[-max_turn_chars:]
        speaker = _normalize(_turn_field(turn, "speaker")).lower() or "unknown"
        lines.append(f"{speaker}: {turn_text}")
    lines.append(f"{MESSAGE_MARKER} {message}")
    return "\n".join(lines)
