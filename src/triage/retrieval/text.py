"""Text helpers for retrieval: tokenization, article representation and query building."""

from __future__ import annotations

import re
from typing import Any

from triage.schemas import KBArticle

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
KB_REF_RE = re.compile(r"\(?\bKB-\d{3}(?:,\s*KB-\d{3})*\)?")

# Small English stop-word list + support-dialogue filler words. Domain words such as
# "no", "not", "can't" are kept on purpose: "no signal" / "not receiving" matter.
STOPWORDS = frozenset(
    """
    a an the and or but if then so of to in on at by for with from as into about over after before
    is are was were be been being am do does did done have has had having i me my mine we our you your
    he she it its they them their this that these those there here what which who whom when where why how
    all any both each few more most other some such only own same than too very s t will just should now
    hi hello hey thanks thank please yes yeah ok okay sure well um uh oh also really just like
    union calling ve ll re d m can could would get got im i'm it's i've i'll
    """.split()
)
# Words that look like stop words but are meaningful for telecom problems.
KEEP = frozenset({"no", "not", "can't", "cannot", "won't", "don't", "didn't", "isn't"})


def light_stem(token: str) -> str:
    """Very small suffix stripper ("calls"->"call", "dropped"->"drop", "charges"->"charg").

    Deliberately simple and dependency-free; good enough to match plural/past forms.
    """
    if len(token) <= 3 or not token.isalpha():
        return token
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "s" and token.endswith("ss"):
                break
            token = token[: -len(suffix)]
            if len(token) >= 4 and token[-1] == token[-2] and token[-1] not in "lsz":
                token = token[:-1]  # dropp -> drop
            break
    if len(token) > 4 and token.endswith("e"):
        token = token[:-1]  # charge -> charg (matches "charged" -> "charg")
    return token


def tokenize(text: str, stem: bool = True) -> list[str]:
    """Lowercase, split into word tokens, drop stop words, optionally stem."""
    tokens = []
    for tok in TOKEN_RE.findall(text.lower().replace("wi-fi", "wifi").replace("e-sim", "esim")):
        if tok in STOPWORDS and tok not in KEEP:
            continue
        tokens.append(light_stem(tok) if stem else tok)
    return tokens


def _strip_refs(text: str) -> str:
    """Remove cross-references like "(KB-018)" - they are noise for retrieval."""
    return " ".join(KB_REF_RE.sub(" ", text).split())


def article_fields(article: KBArticle) -> dict[str, str]:
    """Text of every article field that can be indexed."""
    return {
        "title": article.title,
        "symptoms": ". ".join(article.symptoms),
        "sub_intents": " ".join(s.replace("_", " ") for s in article.sub_intents),
        "intent": article.intent.replace("_", " "),
        "steps": _strip_refs(" ".join(article.steps)),
        "preconditions": _strip_refs(article.preconditions),
        "escalation": _strip_refs(article.escalation),
    }


def article_to_text(article: KBArticle, fields: dict[str, float] | None = None, repeat: bool = True) -> str:
    """Build the indexed text of an article.

    Args:
        article: KB article.
        fields: ``{field: weight}``; fields with weight <= 0 are skipped.
        repeat: if True (BM25) a field with integer weight w is repeated w times, which
            multiplies its term frequency; if False (dense) every used field appears once.
    """
    fields = fields or {"title": 1, "symptoms": 1, "steps": 1}
    texts = article_fields(article)
    parts: list[str] = []
    for name, weight in fields.items():
        if weight <= 0 or name not in texts:
            continue
        times = max(1, int(round(weight))) if repeat else 1
        parts.extend([texts[name]] * times)
    return "\n".join(parts)


def _turn_get(turn: Any, field: str) -> str:
    if isinstance(turn, dict):
        return str(turn.get(field, "") or "")
    return str(getattr(turn, field, "") or "")


def build_query(text: str, context: list[Any] | None = None, cfg: dict[str, Any] | None = None) -> str:
    """Build a retrieval query from the current client message and the dialogue context.

    Unlike the classifier input (``triage.classification.features.build_input``), the query
    contains only *client* turns by default: agent turns are mostly greetings, identity
    checks and generic phrases that hurt BM25. Context is added only when the message is
    short (``short_message_words``), e.g. "yes, still not working", because long messages
    usually describe the problem themselves and old turns would only add noise.

    Args:
        text: current client message.
        context: previous turns, oldest first, as dicts/objects with ``speaker`` and ``text``.
        cfg: the ``query`` section of ``configs/retrieval.yaml``.
    """
    cfg = cfg or {}
    message = " ".join(str(text or "").split())
    if not cfg.get("use_context", True) or not context:
        return message
    min_words = int(cfg.get("short_message_words", 0) or 0)
    if min_words and len(message.split()) >= min_words:
        return message
    speakers = set(cfg.get("context_speakers", ["client"]))
    turns = list(context)[-int(cfg.get("max_context_turns", 3)) :]
    previous = [_turn_get(t, "text") for t in turns if _turn_get(t, "speaker").lower() in speakers]
    previous = [" ".join(p.split()) for p in previous if p.strip()]
    return " ".join([*previous, message]).strip()
