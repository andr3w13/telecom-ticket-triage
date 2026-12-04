"""Entity-level NER evaluation (seqeval, strict mode, IOB2).

Gold and predicted char spans are both converted to BIO over the *same*
word tokenization (``triage.ner.bio.tokenize_words``), so any backend
(rules, transformer, GLiNER) is evaluated identically.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Sequence

from triage.ner.bio import spans_to_bio


def seqeval_report(y_true: list[list[str]], y_pred: list[list[str]]) -> dict[str, Any]:
    """Strict entity-level precision/recall/F1: overall (micro), macro and per type."""
    from seqeval.metrics import classification_report
    from seqeval.scheme import IOB2

    report = classification_report(
        y_true, y_pred, mode="strict", scheme=IOB2, output_dict=True, zero_division=0
    )
    per_type = {
        k: {
            "precision": float(v["precision"]),
            "recall": float(v["recall"]),
            "f1": float(v["f1-score"]),
            "support": int(v["support"]),
        }
        for k, v in report.items()
        if k not in {"micro avg", "macro avg", "weighted avg"}
    }
    micro = report.get("micro avg", {"precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 0})
    macro = report.get("macro avg", {"f1-score": 0.0})
    return {
        "precision": float(micro["precision"]),
        "recall": float(micro["recall"]),
        "f1": float(micro["f1-score"]),
        "macro_f1": float(macro["f1-score"]),
        "support": int(micro["support"]),
        "per_type": per_type,
    }


def evaluate_spans(
    texts: Sequence[str],
    gold_spans: Sequence[Iterable[Any]],
    pred_spans: Sequence[Iterable[Any]],
) -> dict[str, Any]:
    """Evaluate predicted char spans against gold char spans (strict seqeval)."""
    y_true, y_pred = [], []
    for text, gold, pred in zip(texts, gold_spans, pred_spans):
        _, t = spans_to_bio(text, gold)
        _, p = spans_to_bio(text, pred)
        if not t:  # text without words (e.g. only whitespace) -> nothing to score
            continue
        y_true.append(t)
        y_pred.append(p)
    result = seqeval_report(y_true, y_pred)
    result["n_examples"] = len(y_true)
    return result


def evaluate_predictor(
    predict: Callable[[str], list[Any]], examples: Sequence[dict]
) -> dict[str, Any]:
    """Run ``predict(text) -> spans`` on labeled examples and evaluate."""
    texts = [ex["text"] for ex in examples]
    gold = [ex.get("entities", []) for ex in examples]
    pred = [predict(t) for t in texts]
    return evaluate_spans(texts, gold, pred)
