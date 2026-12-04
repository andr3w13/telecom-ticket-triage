"""Text preprocessing: PII masking, normalisation and the "informative turn" filter.

All functions are pure and cheap, so they can run on the whole corpus on a laptop CPU.
"""

from __future__ import annotations

import re

from triage.data.prelabel import prelabel

# ---------------------------------------------------------------------------
# PII masking
# ---------------------------------------------------------------------------
# Order matters: specific patterns (email, card, SSN) before generic digit runs.
_PII_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("<EMAIL>", re.compile(r"\[?[\w.+-]+@[\w-]+\.[\w.]+\]?(\(mailto:[^)]*\))?")),
    ("<CARD>", re.compile(r"\b(?:[\dXx*]{4}[- ]){3}\d{4}\b")),
    ("<SSN>", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("<PHONE>", re.compile(r"\b\d{3}-\d{3,4}-\d{4}(?:-\d{4})?\b")),
    ("<PHONE>", re.compile(r"(?<![\w-])(?:\+?1[ .-]?)?(?:\(\d{3}\)\s?|\d{3}[ .-])?\d{3}[.-]\d{4}\b")),
]
# PIN / passcode / last digits: mask the number that follows the keyword.
_PIN_RX = re.compile(
    r"(?P<kw>\b(?:pin|passcode|pass code|password|security code|verification code|code|cvv|ending in|"
    r"last (?:four|4) digits(?: of [\w ]{1,30}?)?)\b[^\d.?!]{0,25}?)(?P<num>#?\d{3,8})\b",
    re.I,
)
# Long digit runs: account / order / serial / policy numbers -> <ID>
_ID_RX = re.compile(r"(?<![\w$,])(?<!\d\.)#?(?:\d[ -]?){6,}\d\b|#\d{4,}\b|\b[A-Za-z]{1,4}\d{5,}\b|\bX{4,}\d*\b|\*{4,}")
_NAME_RX = re.compile(r"\b(?P<kw>(?i:my (?:full )?name is|this is|name's)) (?P<name>[A-Z][a-z]+(?: [A-Z][a-z]+)?)")
_ADDRESS_RX = re.compile(
    r"\b\d{1,5} [A-Z][a-z]+(?: [A-Z][a-z]+)? (?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Way|Court|Ct)\b\.?"
    r"(?:,? (?:Apt|Apartment|Suite|Unit) ?\w+)?"
)
# Bare 4-digit answers ("Sure, it's 1234.") are PINs in this corpus (the agent asks for a PIN).
_BARE_PIN_RX = re.compile(r"\b(?P<pre>(?:it's|it is|its)\s+)(?P<num>\d{4,6})\b(?=\W*$|[.,!?])", re.I)


def mask_pii(text: str) -> str:
    """Replace personal data with placeholders: <EMAIL>, <CARD>, <SSN>, <PHONE>, <PIN>, <ID>, <NAME>, <ADDRESS>.

    Amounts (``$50``), data volumes (``5GB``), years and device models are kept.
    """
    if not text:
        return text
    for token, rx in _PII_PATTERNS:
        text = rx.sub(token, text)
    text = _PIN_RX.sub(lambda m: m.group("kw") + "<PIN>", text)
    text = _BARE_PIN_RX.sub(lambda m: m.group("pre") + "<PIN>", text)
    text = _ADDRESS_RX.sub("<ADDRESS>", text)
    text = _ID_RX.sub("<ID>", text)
    text = _NAME_RX.sub(lambda m: m.group("kw") + " <NAME>", text)
    return text


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
_WS_RX = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Light normalisation: unify quotes, collapse whitespace/newlines, strip.

    We deliberately do NOT fix typos or lowercase: the corpus noise is part of the task,
    and NER spans must point into the exact stored text.
    """
    if not text:
        return ""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return _WS_RX.sub(" ", text).strip()


def preprocess(text: str) -> str:
    """normalize + mask PII (the exact text that goes into the dataset)."""
    return mask_pii(normalize_text(text))


# ---------------------------------------------------------------------------
# Informativeness filter
# ---------------------------------------------------------------------------
_COURTESY_RX = re.compile(
    r"^\W*(?:\(\w+\)\s*)?(?:no,? )?(?:that'?s (?:all|it|everything)|nope|thanks?|thank you|bye|goodbye|have a (?:good|great|nice)|"
    r"you too|hi|hello|hey|good (?:morning|afternoon|evening)|great|perfect|awesome|wonderful|excellent|"
    r"i appreciate|that was the only)\b",
    re.I,
)
_IDENT_RX = re.compile(
    r"\b(?:my (?:account |phone |full |billing |identification |id |policy |order |serial )?(?:pin|number|name|address|email|"
    r"password|username|date of birth|dob|zip)|it's <(?:PIN|ID|PHONE)>|<(?:PIN|ID|PHONE|NAME|EMAIL|ADDRESS|SSN|CARD)>|"
    r"\(provides [^)]*\)|\(gives [^)]*\)|\[insert [^\]]*\]|last (?:four|4) digits|security question)",
    re.I,
)
_FILLER_RX = re.compile(
    r"^\W*(?:\(\w+[^)]*\)\s*|\*\w+[^*]*\*\s*)*(?:yes|yeah|yep|no|nope|okay|ok|sure|alright|all right|fine|hmm+|uh+|um+|oh|"
    r"got it|i see|that (?:sounds|would be)|please|go ahead|i'?ll (?:try|give|do|check)|let me|i understand|"
    r"i(?:'ve| have) (?:tried|done|checked)|i(?:'m| am) (?:ready|here)|done|right|exactly|correct|that'?s (?:right|correct|fine))\b",
    re.I,
)
_STAGE_ONLY_RX = re.compile(r"^\W*(?:\([^)]*\)|\*[^*]*\*)\W*$")


def turn_category(text: str, min_chars: int = 15, min_words: int = 4, max_chars: int = 1200) -> str:
    """Classify a (preprocessed) client turn for sampling purposes.

    Returns one of:
      ``informative``    - describes a problem / request (kept for labeling),
      ``courtesy``       - greeting / thanks / goodbye (source for the small ``other`` class),
      ``identification`` - only gives PIN, account number, name, address ...,
      ``filler``         - short acknowledgement ("Yes, please.", "I've tried that already."),
      ``too_short`` / ``too_long`` / ``stage_direction``.
    """
    t = text.strip()
    words = t.split()
    if _STAGE_ONLY_RX.match(t):
        return "stage_direction"
    if len(t) > max_chars:
        return "too_long"
    hit = prelabel(t)
    topical = hit is not None and hit[0] != "other"
    n_words = len(words)
    if _COURTESY_RX.match(t) and not topical and n_words <= 15:
        return "courtesy"
    if len(t) < min_chars or n_words < min_words:
        return "courtesy" if _COURTESY_RX.match(t) else "too_short"
    if _IDENT_RX.search(t) and not topical and n_words <= 25:
        return "identification"
    if _FILLER_RX.match(t) and not topical and n_words <= 12:
        return "filler"
    if not topical and n_words < 8:
        return "filler"
    return "informative"


def is_informative(text: str, **kwargs) -> bool:
    """True if the turn is worth labeling as a problem/request turn."""
    return turn_category(text, **kwargs) == "informative"
