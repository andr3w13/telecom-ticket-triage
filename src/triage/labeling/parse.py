"""Parse and validate LLM answers; convert entity texts into char spans.

The LLM returns ``{"intent", "sub_intent", "sentiment", "urgency", "entities": [{"text", "label"}]}``.
Offsets are computed here by searching the entity text inside the message (LLMs are bad at offsets).
"""

from __future__ import annotations

import json
import re

_FENCE_RX = re.compile(r"```(?:json)?\s*(.*?)```", re.S)
_LEADING_TRIM_RX = re.compile(r"^(?:my|the|a|an|our|your|since|for|on|in|at|from|about)\s+", re.I)
_EDGE_PUNCT = " \t\"'.,;:!?()[]{}"


def extract_json(raw: str) -> dict | None:
    """Return the first JSON object found in ``raw`` (handles ```json fences and surrounding text)."""
    if not raw:
        return None
    m = _FENCE_RX.search(raw)
    candidates = [m.group(1)] if m else []
    candidates.append(raw)
    for cand in candidates:
        start = cand.find("{")
        while start != -1:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(cand)):
                ch = cand[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                elif ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(cand[start : i + 1])
                        except json.JSONDecodeError:
                            break
                        return obj if isinstance(obj, dict) else None
            start = cand.find("{", start + 1)
    return None


def _norm(value) -> str:
    return str(value or "").strip().lower().replace(" ", "_").replace("-", "_")


def merge_sub_intent(intent: str, sub_intent: str, taxonomy: dict) -> str:
    """Map a sub-intent merged in taxonomy revision 1.1 (``v1_merges``) to its new name; others unchanged."""
    return taxonomy.get("v1_merges", {}).get(intent, {}).get(sub_intent, sub_intent)


def validate_label(obj: dict | None, taxonomy: dict) -> tuple[dict | None, list[str]]:
    """Check an answer against the taxonomy. Returns ``(clean_label, errors)``.

    Light normalisation is applied (case, spaces, "intent/sub" written in one field).
    ``clean_label`` is None when there are errors.
    """
    if not isinstance(obj, dict):
        return None, ["no JSON object in the answer"]
    errors: list[str] = []
    intents = taxonomy["intents"]
    intent = _norm(obj.get("intent"))
    sub = _norm(obj.get("sub_intent"))
    if "/" in intent and not sub:
        intent, sub = intent.split("/", 1)
    if "/" in sub:
        sub = sub.split("/", 1)[1]
    sub = merge_sub_intent(intent, sub, taxonomy)
    if intent not in intents:
        errors.append(f"unknown intent '{intent}'; allowed: {', '.join(intents)}")
    elif sub not in intents[intent]:
        errors.append(f"sub_intent '{sub}' is not allowed for intent '{intent}'; allowed: {', '.join(intents[intent])}")
    sentiment = _norm(obj.get("sentiment"))
    if sentiment not in taxonomy["sentiment"]:
        errors.append(f"sentiment must be one of {taxonomy['sentiment']}")
    urgency = _norm(obj.get("urgency"))
    if urgency not in taxonomy["urgency"]:
        errors.append(f"urgency must be one of {taxonomy['urgency']}")

    entities = obj.get("entities", [])
    if entities is None:
        entities = []
    if not isinstance(entities, list):
        errors.append("entities must be a list")
        entities = []
    clean_ents = []
    allowed = set(taxonomy["entities"])
    for e in entities:
        if isinstance(e, dict):
            text, label = str(e.get("text", "")).strip(), str(e.get("label", "")).strip().upper()
        elif isinstance(e, (list, tuple)) and len(e) == 2:
            text, label = str(e[0]).strip(), str(e[1]).strip().upper()
        else:
            continue
        if text and label in allowed:  # unknown labels are silently dropped (not worth a retry)
            clean_ents.append({"text": text, "label": label})
    if errors:
        return None, errors
    return {"intent": intent, "sub_intent": sub, "sentiment": sentiment, "urgency": urgency, "entities": clean_ents}, []


def _trim(text: str, label: str = "") -> str:
    """Remove edge punctuation and a leading article / possessive / preposition (span rules of P3).

    Exception: TIME_PERIOD keeps a leading "the" ("the past two days").
    """
    t = text.strip(_EDGE_PUNCT)
    prev = None
    while prev != t:
        prev = t
        if label == "TIME_PERIOD" and t.lower().startswith("the "):
            break
        t = _LEADING_TRIM_RX.sub("", t).strip(_EDGE_PUNCT)
    return t


def _is_word_boundary(text: str, start: int, end: int) -> bool:
    left_ok = start == 0 or not text[start - 1].isalnum()
    right_ok = end == len(text) or not text[end].isalnum()
    return left_ok and right_ok


def _find(text: str, needle: str, from_pos: int) -> int:
    """Case-insensitive search for ``needle`` on word boundaries starting at ``from_pos`` (-1 if absent)."""
    low, nlow = text.lower(), needle.lower()
    pos = low.find(nlow, from_pos)
    while pos != -1:
        if _is_word_boundary(text, pos, pos + len(needle)):
            return pos
        pos = low.find(nlow, pos + 1)
    return -1


def entities_to_spans(text: str, entities: list[dict]) -> tuple[list[dict], list[dict]]:
    """Map ``[{"text", "label"}]`` to char spans in ``text``.

    * the text is first trimmed (articles / possessives / prepositions / edge punctuation are not part
      of a span), then searched case-insensitively on word boundaries; the untrimmed text is a fallback;
    * the same entity text listed twice maps to successive occurrences;
    * overlapping spans: the longer one wins (no nested entities).
    Returns ``(spans, dropped)``; each span is ``{"start", "end", "label", "text"}`` with
    ``text == message[start:end]``.
    """
    cursor: dict[str, int] = {}
    found: list[dict] = []
    dropped: list[dict] = []
    for ent in entities:
        for candidate in (_trim(ent["text"], ent["label"]), ent["text"]):
            if not candidate:
                continue
            key = candidate.lower()
            pos = _find(text, candidate, cursor.get(key, 0))
            if pos == -1 and cursor.get(key, 0) > 0:  # listed twice but occurs once -> duplicate, skip
                pos = -2
            if pos >= 0:
                cursor[key] = pos + len(candidate)
                found.append({"start": pos, "end": pos + len(candidate), "label": ent["label"],
                              "text": text[pos : pos + len(candidate)]})
                break
            if pos == -2:
                break
        else:
            dropped.append(ent)
    # resolve overlaps: longest first, then by position
    found.sort(key=lambda s: (-(s["end"] - s["start"]), s["start"]))
    spans: list[dict] = []
    for s in found:
        if all(s["end"] <= o["start"] or s["start"] >= o["end"] for o in spans):
            spans.append(s)
        else:
            dropped.append({"text": s["text"], "label": s["label"], "reason": "overlap"})
    spans.sort(key=lambda s: s["start"])
    return spans, dropped
