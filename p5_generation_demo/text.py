"""Text helpers for drafts: sentence splitting, citation markers, tokenization.

Pure Python, no heavy dependencies. Used by draft post-processing, the
groundedness checker, the mock LLM backend and evaluation.
"""

from __future__ import annotations

import re

# A citation group: [KB-001] or [KB-001, KB-002] / [KB-001; KB-002].
CITATION_GROUP_RE = re.compile(r"\[\s*(KB-\d+(?:\s*[,;]\s*KB-\d+)*)\s*\]")
KB_ID_RE = re.compile(r"KB-\d+")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_ENUMERATOR_RE = re.compile(r"^\(?\d{1,2}[.)]$")
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\(?\d{1,2}[.)])\s+")
_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "approx.", "vs.", "mr.", "mrs.", "dr.", "no.")
_WORD_RE = re.compile(r"[a-z0-9]+")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")

# Short courtesy sentences are not factual claims and are exempt from the
# groundedness check (unless they carry a citation).
_COURTESY_RE = re.compile(
    r"^(hi|hello|hey|dear|good (morning|afternoon|evening)|thank|thanks|sorry|"
    r"i'?m sorry|i am sorry|we'?re sorry|we are sorry|apologi|we apologi|i apologi|"
    r"i understand|we understand|i can see|happy to help|glad to help|"
    r"let (me|us) know|please let (me|us) know|if you have any|feel free|"
    r"have a (great|nice|good)|best regards|kind regards|regards)\b",
    re.IGNORECASE,
)

STOPWORDS = frozenset(
    """
    a an the and or but if then than so as of to in on at by for from with without into onto
    over under about after before during until while is are was were be been being am do does
    did done have has had having i me my we us our you your yours he she it its they them their
    this that these those there here what which who whom whose when where why how all any both
    each few more most other some such only own same too very can could will would shall should
    may might must not no nor just also please kindly try make sure need needs let lets get got
    able via per up down out off again once now still yet already one
    """.split()
)


def extract_citations(text: str) -> list[str]:
    """Return KB ids cited in ``text`` in order of first appearance (unique)."""
    seen: list[str] = []
    for group in CITATION_GROUP_RE.findall(text):
        for kb_id in KB_ID_RE.findall(group):
            if kb_id not in seen:
                seen.append(kb_id)
    return seen


def strip_citations(text: str) -> str:
    """Remove all ``[KB-xxx]`` markers and tidy whitespace before punctuation."""
    text = CITATION_GROUP_RE.sub("", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def keep_citations(text: str, allowed: set[str]) -> str:
    """Drop cited ids that are not in ``allowed``; remove groups that become empty."""

    def _replace(match: re.Match) -> str:
        ids = [i for i in KB_ID_RE.findall(match.group(1)) if i in allowed]
        return f"[{', '.join(ids)}]" if ids else ""

    text = CITATION_GROUP_RE.sub(_replace, text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def strip_bullet(text: str) -> str:
    """Remove a leading list marker such as '- ', '* ', '1. ', '2) '."""
    return _BULLET_PREFIX_RE.sub("", text, count=1)


def _split_line(line: str) -> list[str]:
    parts = [p for p in _SENTENCE_SPLIT_RE.split(line.strip()) if p]
    merged: list[str] = []
    for part in parts:
        if merged and (
            _ENUMERATOR_RE.match(merged[-1])                      # "1." + "Restart ..."
            or merged[-1].lower().endswith(_ABBREVIATIONS)          # "e.g." + "..."
        ):
            merged[-1] = f"{merged[-1]} {part}"
        elif merged and CITATION_GROUP_RE.match(part):
            # "Restart the phone. [KB-001] Then ..." -> citation belongs to the previous sentence
            m = CITATION_GROUP_RE.match(part)
            merged[-1] = f"{merged[-1]} {m.group(0)}"
            rest = part[m.end():].strip()
            if rest:
                merged.append(rest)
        else:
            merged.append(part)
    return merged


def split_sentences_with_layout(text: str) -> list[tuple[str, bool]]:
    """Split text into sentences, remembering which ones start a new line.

    Returns a list of ``(sentence, starts_new_line)``. Citation markers stay
    attached to the sentence they follow.
    """
    result: list[tuple[str, bool]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        for i, sentence in enumerate(_split_line(line)):
            if CITATION_GROUP_RE.fullmatch(sentence.strip()) and result:
                # A line that is only a citation: attach it to the previous sentence.
                prev, nl = result[-1]
                result[-1] = (f"{prev} {sentence.strip()}", nl)
                continue
            result.append((sentence, i == 0))
    return result


def split_sentences(text: str) -> list[str]:
    """Split a draft into sentences (citations stay attached)."""
    return [s for s, _ in split_sentences_with_layout(text)]


def join_sentences(items: list[tuple[str, bool]]) -> str:
    """Inverse of :func:`split_sentences_with_layout` (keeps line structure)."""
    out = ""
    for sentence, new_line in items:
        if not out:
            out = sentence
        elif new_line:
            out += "\n" + sentence
        else:
            out += " " + sentence
    return out.strip()


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def content_token_list(text: str) -> list[str]:
    """Lower-cased, crudely stemmed content words in order (stopwords removed)."""
    words = _WORD_RE.findall(text.lower())
    return [_stem(w) for w in words if w not in STOPWORDS and (len(w) > 2 or w.isdigit())]


def content_tokens(text: str) -> set[str]:
    """Set of content words, see :func:`content_token_list`."""
    return set(content_token_list(text))


def numbers(text: str) -> set[str]:
    """All numbers mentioned in ``text`` (e.g. '86', '9.99')."""
    return {n.replace(",", ".") for n in _NUMBER_RE.findall(text)}


def is_claim(sentence: str) -> bool:
    """Whether a sentence makes a factual/instructional claim that must be grounded.

    Courtesy phrases ("Thanks for reaching out", "Sorry to hear that") without a
    citation are not claims. Sentences with no content words are not claims either.
    """
    if extract_citations(sentence):
        return True
    clean = strip_bullet(strip_citations(sentence))
    if not content_tokens(clean):
        return False
    # Long sentences that merely start politely may still contain instructions.
    is_courtesy = bool(_COURTESY_RE.match(clean)) and len(clean.split()) <= 15
    return not is_courtesy
