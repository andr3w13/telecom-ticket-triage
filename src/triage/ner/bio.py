"""Conversions between char-offset entity spans and word-level BIO tags.

The data contract stores entities as char spans over ``text``
(``{"start", "end", "label", "text"}``). Sequence models and seqeval work
with word-level BIO tags. This module is the single place where the two
representations are converted, so that training, inference and evaluation
use exactly the same word tokenization.

BIO scheme used everywhere: IOB2 (every entity starts with ``B-``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

# Word tokenizer. Order of alternatives matters:
#   1. numbers with inner separators: "25.50", "1,000", "3:30"
#   2. words, optionally hyphenated: "wi-fi", "e-sim", "10gb", "iphone"
#   3. any single non-space, non-word character: "$", ".", "'", "/"
# Apostrophes and slashes are separate tokens, so "iphone's" -> "iphone", "'", "s"
# and "3g/4g" -> "3g", "/", "4g". This keeps entity boundaries on word edges.
_WORD_RE = re.compile(r"\d+(?:[.,:]\d+)+|\w+(?:-\w+)*|[^\w\s]")

IGNORE_INDEX = -100  # label id ignored by the PyTorch cross-entropy loss


@dataclass(frozen=True)
class Word:
    text: str
    start: int
    end: int


def tokenize_words(text: str) -> list[Word]:
    """Split ``text`` into words with char offsets (punctuation-robust)."""
    return [Word(m.group(), m.start(), m.end()) for m in _WORD_RE.finditer(text)]


def _span_get(span: Any, key: str) -> Any:
    """Read a field from a dict-like span or a pydantic ``Entity``."""
    return span[key] if isinstance(span, dict) else getattr(span, key)


def _drop_overlaps(spans: Iterable[Any]) -> list[tuple[int, int, str]]:
    """Sort spans and drop ones overlapping an earlier (longer-first) span."""
    items = sorted(
        ((_span_get(s, "start"), _span_get(s, "end"), _span_get(s, "label")) for s in spans),
        key=lambda x: (x[0], -(x[1] - x[0])),
    )
    kept: list[tuple[int, int, str]] = []
    for start, end, label in items:
        if end <= start:
            continue
        if kept and start < kept[-1][1]:
            continue  # overlaps the previous kept span -> nested/duplicate, skip
        kept.append((start, end, label))
    return kept


def spans_to_bio(text: str, spans: Iterable[Any]) -> tuple[list[Word], list[str]]:
    """Convert char spans to (words, IOB2 tags).

    A word belongs to a span if they overlap by at least one character, so
    spans that cut a word in the middle are expanded to whole words.
    Overlapping spans are resolved by keeping the earlier (then longer) one.
    """
    words = tokenize_words(text)
    tags = ["O"] * len(words)
    for start, end, label in _drop_overlaps(spans):
        inside = [i for i, w in enumerate(words) if w.start < end and w.end > start]
        for k, i in enumerate(inside):
            if tags[i] != "O":
                continue  # word already taken by a previous span
            tags[i] = ("B-" if k == 0 else "I-") + label
    return words, tags


def bio_to_spans(text: str, words: Sequence[Word], tags: Sequence[str]) -> list[dict]:
    """Convert word-level tags back to char spans.

    Lenient decoding: an ``I-X`` that does not continue an ``X`` entity starts
    a new entity (common in model output). The span covers the first word
    start to the last word end, including the characters between them.
    """
    spans: list[dict] = []
    cur: dict | None = None
    for word, tag in zip(words, tags):
        if tag == "O" or not tag:
            cur = None
            continue
        prefix, _, label = tag.partition("-")
        if prefix == "B" or cur is None or cur["label"] != label:
            cur = {"start": word.start, "end": word.end, "label": label}
            spans.append(cur)
        else:
            cur["end"] = word.end
    for s in spans:
        s["text"] = text[s["start"]:s["end"]]
    return spans


def build_label_list(entity_types: Sequence[str]) -> list[str]:
    """``["O", "B-X", "I-X", ...]`` in a stable order (index = label id)."""
    labels = ["O"]
    for t in entity_types:
        labels += [f"B-{t}", f"I-{t}"]
    return labels


def align_labels_with_tokens(
    word_ids: Sequence[int | None],
    word_label_ids: Sequence[int],
    label_all_subwords: bool = False,
) -> list[int]:
    """Map word-level label ids onto subword tokens of a HF tokenizer.

    ``word_ids`` is ``encoding.word_ids()`` from a fast tokenizer called with
    ``is_split_into_words=True``. Special tokens get ``IGNORE_INDEX``.
    By default only the first subword of a word carries the label and the
    rest are ignored in the loss (standard HF token-classification recipe).
    """
    aligned: list[int] = []
    prev: int | None = None
    for wid in word_ids:
        if wid is None:
            aligned.append(IGNORE_INDEX)
        elif wid != prev:
            aligned.append(word_label_ids[wid])
        else:
            aligned.append(word_label_ids[wid] if label_all_subwords else IGNORE_INDEX)
        prev = wid
    return aligned


def first_subword_predictions(
    word_ids: Sequence[int | None], token_pred_ids: Sequence[int], n_words: int
) -> list[int | None]:
    """Collect the prediction of the first subword of every word.

    Words cut off by truncation get ``None``.
    """
    out: list[int | None] = [None] * n_words
    prev: int | None = None
    for wid, pid in zip(word_ids, token_pred_ids):
        if wid is not None and wid != prev and wid < n_words:
            out[wid] = int(pid)
        prev = wid
    return out
