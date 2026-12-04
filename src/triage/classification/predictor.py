"""Inference wrapper for trained classifiers (sklearn baseline or HF transformer).

Every trained model directory contains ``meta.json`` (written by ``train.py``)
plus either ``model.joblib`` (baseline) or HF files (``config.json``,
weights, tokenizer). ``TextClassifier.load(model_dir)`` reads ``meta.json`` and
picks the right backend; torch/transformers are imported only for transformers.

Usage::

    clf = TextClassifier.load("models/intent_transformer")
    clf.predict("my internet is slow", context=[{"speaker": "agent", "text": "Hi!"}])
    # {"label": "mobile_data", "confidence": 0.93}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from triage.classification.data import FLAT_SEPARATOR, resolve_path
from triage.classification.features import build_input

META_FILE = "meta.json"
SKLEARN_FILE = "model.joblib"


def softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True)


class _SklearnBackend:
    def __init__(self, model_dir: Path) -> None:
        import joblib

        self.pipeline = joblib.load(model_dir / SKLEARN_FILE)
        self.labels = [str(c) for c in self.pipeline.classes_]

    def proba(self, inputs: list[str]) -> np.ndarray:
        if hasattr(self.pipeline, "predict_proba"):
            return np.asarray(self.pipeline.predict_proba(inputs))
        # LinearSVC has no probabilities: softmax over margins is a pseudo-confidence.
        scores = np.asarray(self.pipeline.decision_function(inputs), dtype=float)
        if scores.ndim == 1:  # binary case
            scores = np.stack([-scores, scores], axis=1)
        return softmax(scores)


class _HFBackend:
    def __init__(self, model_dir: Path, meta: dict[str, Any], device: str | None, batch_size: int) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.tokenizer.truncation_side = "left"  # keep the current message, cut old context
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(self.device).eval()
        id2label = self.model.config.id2label
        self.labels = [str(id2label[i]) for i in range(len(id2label))]
        self.max_length = int(meta.get("max_length", 256))
        self.temperature = float(meta.get("temperature", 1.0))
        self.batch_size = batch_size

    def proba(self, inputs: list[str]) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(inputs), self.batch_size):
                enc = self.tokenizer(
                    inputs[i : i + self.batch_size],
                    truncation=True,
                    max_length=self.max_length,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits.float() / self.temperature
                out.append(self.torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.zeros((0, len(self.labels)))


class TextClassifier:
    """Single-label text classifier with a uniform API for all model types."""

    def __init__(self, backend: Any, meta: dict[str, Any]) -> None:
        self.backend = backend
        self.meta = meta
        self.labels: list[str] = backend.labels
        self.use_context = bool(meta.get("use_context", True))
        self.max_context_turns = int(meta.get("max_context_turns", 3))

    @classmethod
    def load(cls, model_dir: str, device: str | None = None, batch_size: int = 32) -> "TextClassifier":
        """Load a model saved by ``train_baseline``/``train_transformer``.

        ``device`` matters only for transformers (default: cuda if available).
        """
        path = resolve_path(model_dir)
        meta_path = path / META_FILE
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} not found: train the model first or check the path")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("model_type") == "transformer":
            backend = _HFBackend(path, meta, device, batch_size)
        else:
            backend = _SklearnBackend(path)
        return cls(backend, meta)

    def _inputs(self, texts: list[str], contexts: list[list[dict] | None] | None) -> list[str]:
        if contexts is None:
            contexts = [None] * len(texts)
        if len(contexts) != len(texts):
            raise ValueError("texts and contexts must have the same length")
        return [
            build_input(t, c, use_context=self.use_context, max_context_turns=self.max_context_turns)
            for t, c in zip(texts, contexts)
        ]

    def predict_proba_batch(self, texts: list[str], contexts: list[list[dict] | None] | None = None) -> np.ndarray:
        """Probability matrix of shape (n_texts, n_labels); columns follow ``self.labels``."""
        if not texts:
            return np.zeros((0, len(self.labels)))
        return self.backend.proba(self._inputs(texts, contexts))

    def predict_proba(self, text: str, context: list[dict] | None = None) -> dict[str, float]:
        """``{label: probability}`` for one message."""
        probs = self.predict_proba_batch([text], [context])[0]
        return {lab: float(p) for lab, p in zip(self.labels, probs)}

    def predict_batch(self, texts: list[str], contexts: list[list[dict] | None] | None = None) -> list[dict]:
        probs = self.predict_proba_batch(texts, contexts)
        idx = probs.argmax(axis=1) if len(probs) else []
        return [{"label": self.labels[i], "confidence": float(probs[row, i])} for row, i in enumerate(idx)]

    def predict(self, text: str, context: list[dict] | None = None) -> dict:
        return self.predict_batch([text], [context])[0]


def sub_intent_from_proba(proba: dict[str, float], intent: str | None = None) -> dict[str, Any]:
    """Pick a sub-intent from flat ``"intent/sub_intent"`` probabilities.

    If ``intent`` is given, only sub-intents of that intent are considered and
    their probabilities are renormalized (hierarchical consistency: the
    sub-intent never contradicts the predicted intent). Falls back to the global
    argmax if the intent has no sub-intent labels in the model.

    Returns ``{"label": "slow_speed", "confidence": 0.8, "full_label": "mobile_data/slow_speed"}``.
    """
    candidates = proba
    if intent is not None:
        prefix = f"{intent}{FLAT_SEPARATOR}"
        restricted = {k: v for k, v in proba.items() if k.startswith(prefix)}
        total = sum(restricted.values())
        if restricted and total > 0:
            candidates = {k: v / total for k, v in restricted.items()}
    full_label = max(candidates, key=candidates.get)
    short = full_label.split(FLAT_SEPARATOR, 1)[-1]
    return {"label": short, "confidence": float(candidates[full_label]), "full_label": full_label}


class ClassificationModule:
    """Intent + sub-intent for the pipeline (module interface from CLAUDE.md: load/predict).

    Config (``configs/models/classification.yaml``)::

        intent_model_dir: models/intent_transformer
        sub_intent_model_dir: models/sub_intent_transformer
        hierarchical: true      # restrict sub-intent to the predicted intent
        device: cpu
    """

    def __init__(self, intent_clf: TextClassifier, sub_intent_clf: TextClassifier | None, hierarchical: bool = True):
        self.intent_clf = intent_clf
        self.sub_intent_clf = sub_intent_clf
        self.hierarchical = hierarchical

    @classmethod
    def load(cls, config: dict[str, Any]) -> "ClassificationModule":
        device = config.get("device")
        intent_clf = TextClassifier.load(config["intent_model_dir"], device=device)
        sub_dir = config.get("sub_intent_model_dir")
        sub_clf = TextClassifier.load(sub_dir, device=device) if sub_dir else None
        return cls(intent_clf, sub_clf, hierarchical=bool(config.get("hierarchical", True)))

    def predict(self, text: str, context: list[dict] | None = None) -> dict[str, dict]:
        intent = self.intent_clf.predict(text, context)
        if self.sub_intent_clf is None:
            sub = {"label": "unknown", "confidence": 0.0}
        else:
            proba = self.sub_intent_clf.predict_proba(text, context)
            sub = sub_intent_from_proba(proba, intent["label"] if self.hierarchical else None)
            sub = {"label": sub["label"], "confidence": sub["confidence"]}
        return {"intent": intent, "sub_intent": sub}
