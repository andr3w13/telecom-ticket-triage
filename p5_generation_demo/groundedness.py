"""Groundedness check: is every claim of a draft supported by the KB articles?

Methods:

* ``lexical`` -- share of the sentence's content words found in an article
  (CPU, no models). Cheap fallback; underestimates support for paraphrases.
* ``nli``     -- cross-encoder NLI (default ``cross-encoder/nli-deberta-v3-base``):
  P(entailment | premise=article or one of its steps, hypothesis=sentence).
  Needs torch + transformers (Colab). Falls back to ``lexical`` with a warning
  when they are missing.
* ``hybrid``  -- supported if NLI says so OR lexical overlap is very high.

With ``strict_numbers`` every number in a sentence must occur in the article
that supports it (catches invented prices, codes, durations).

Courtesy sentences ("Thank you for contacting us.") are not claims and are
not checked, see :func:`p5_generation_demo.text.is_claim`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from p5_generation_demo.prompts import article_text
from p5_generation_demo.text import (
    content_tokens,
    extract_citations,
    is_claim,
    numbers,
    split_sentences,
    strip_bullet,
    strip_citations,
)
from p4_retrieval.schemas import KBArticle

logger = logging.getLogger(__name__)

METHODS = ("lexical", "nli", "hybrid")
DEFAULTS = {
    "lexical_threshold": 0.5,
    "hybrid_lexical_threshold": 0.8,
    "nli_model": "cross-encoder/nli-deberta-v3-base",
    "nli_threshold": 0.5,
    "strict_numbers": True,
}

_NLI_CACHE: dict[str, tuple] = {}  # model name -> (tokenizer, model, entailment index)


@dataclass
class SentenceSupport:
    """Support verdict for one sentence of a draft."""

    sentence: str                 # original sentence (with citation markers)
    clean: str                    # text that was checked (no markers / bullets)
    cited: list[str] = field(default_factory=list)
    is_claim: bool = True
    score: float = 0.0            # best support score over articles (0..1)
    best_kb_id: str | None = None
    supported: bool = True


def _lexical_score(sentence: str, evidence: str) -> float:
    tokens = content_tokens(sentence)
    if not tokens:
        return 1.0
    return len(tokens & content_tokens(evidence)) / len(tokens)


def _numbers_ok(sentence: str, evidence: str) -> bool:
    return numbers(sentence) <= numbers(evidence)


def _load_nli(model_name: str) -> tuple:
    if model_name in _NLI_CACHE:
        return _NLI_CACHE[model_name]
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    labels = {i: str(l).lower() for i, l in model.config.id2label.items()}
    entail_idx = next(i for i, l in labels.items() if l.startswith("entail"))
    _NLI_CACHE[model_name] = (tokenizer, model, entail_idx)
    return _NLI_CACHE[model_name]


def nli_entailment(premises: list[str], hypothesis: str, model_name: str) -> list[float]:
    """P(entailment) of ``hypothesis`` for each premise (batched)."""
    import torch

    tokenizer, model, entail_idx = _load_nli(model_name)
    inputs = tokenizer(
        premises,
        [hypothesis] * len(premises),
        truncation=True,
        max_length=512,
        padding=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[:, entail_idx]
    return probs.tolist()


def _nli_available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


def _premises(article: KBArticle) -> list[str]:
    """Whole article + each step separately (short premises work better for NLI)."""
    steps = [f"{article.title}. {step}" for step in article.steps]
    return [article_text(article), *steps]


def score_sentences(
    sentences: list[str],
    articles: list[KBArticle],
    method: str = "nli",
    cfg: dict | None = None,
) -> list[SentenceSupport]:
    """Check each sentence against the articles and return per-sentence verdicts."""
    cfg = {**DEFAULTS, **(cfg or {})}
    if method not in METHODS:
        raise ValueError(f"Unknown groundedness method '{method}', use one of {METHODS}")
    if method in ("nli", "hybrid") and not _nli_available():
        logger.warning("torch/transformers not installed: groundedness method '%s' -> 'lexical'", method)
        method = "lexical"

    evidence = {a.kb_id: article_text(a) for a in articles}
    results: list[SentenceSupport] = []
    for sentence in sentences:
        clean = strip_bullet(strip_citations(sentence))
        item = SentenceSupport(sentence=sentence, clean=clean, cited=extract_citations(sentence))
        item.is_claim = is_claim(sentence)
        if not item.is_claim:
            results.append(item)
            continue
        if not articles:
            item.supported, item.score = False, 0.0
            results.append(item)
            continue

        candidates = []  # (supported, score, is_cited, kb_id)
        for article in articles:
            text = evidence[article.kb_id]
            lex = _lexical_score(clean, text)
            if method == "lexical":
                score, ok = lex, lex >= cfg["lexical_threshold"]
            else:
                score = max(nli_entailment(_premises(article), clean, cfg["nli_model"]))
                ok = score >= cfg["nli_threshold"]
                if method == "hybrid" and lex >= cfg["hybrid_lexical_threshold"]:
                    score, ok = max(score, lex), True
            if cfg["strict_numbers"] and not _numbers_ok(clean, text):
                score, ok = 0.0, False
            candidates.append((ok, score, article.kb_id in item.cited, article.kb_id))
        # Prefer a supporting article, then the highest score, then a cited one.
        item.supported, item.score, _, item.best_kb_id = max(candidates)
        results.append(item)
    return results


def check(
    draft_text: str,
    articles: list[KBArticle],
    method: str = "nli",
    cfg: dict | None = None,
) -> tuple[bool, list[str]]:
    """Return ``(grounded, unsupported_sentences)`` for a draft.

    ``grounded`` is True when every claim sentence is supported by at least one
    of ``articles``. ``cfg`` may override thresholds (see ``groundedness`` in
    generation.yaml).
    """
    verdicts = score_sentences(split_sentences(draft_text), articles, method, cfg)
    unsupported = [v.sentence for v in verdicts if v.is_claim and not v.supported]
    return not unsupported, unsupported
