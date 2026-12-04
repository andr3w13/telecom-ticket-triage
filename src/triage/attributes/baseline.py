"""TF-IDF + Logistic Regression baseline for sentiment / urgency (CPU, seconds).

Own lightweight implementation (sklearn only) so P3 does not block on P2's
training framework. The transformer models are trained with P2's
``triage.classification.train.train_transformer`` (see notebook 20).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from triage.ner.data import resolve_path

MODEL_FILE = "model.joblib"
META_FILE = "meta.json"


def format_input(
    text: str,
    context: list[dict] | None = None,
    use_context: bool = False,
    max_context_turns: int = 3,
) -> str:
    """Model input: optionally the last turns of context, then the message.

    ``"agent: ... | client: ... [SEP] <message>"``. The same function is used at
    training and prediction time, so the format is always consistent.
    """
    if not use_context or not context:
        return text
    turns = []
    for t in context[-max_context_turns:]:
        speaker = t.get("speaker", "") if isinstance(t, dict) else getattr(t, "speaker", "")
        turn_text = t.get("text", "") if isinstance(t, dict) else getattr(t, "text", "")
        turns.append(f"{speaker}: {turn_text}")
    return " | ".join(turns) + " [SEP] " + text


class TfidfAttributeModel:
    """Word (1-2) + char (2-5) TF-IDF features, balanced logistic regression."""

    def __init__(self, label_field: str, params: dict | None = None) -> None:
        self.label_field = label_field
        self.params = dict(params or {})
        self.use_context = bool(self.params.get("use_context", False))
        self.max_context_turns = int(self.params.get("max_context_turns", 3))
        self.pipeline = None

    def _build(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import FeatureUnion, Pipeline

        p = self.params
        features = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=int(p.get("min_df", 1)),
                                     sublinear_tf=True, lowercase=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                     min_df=int(p.get("min_df", 1)), sublinear_tf=True)),
        ])
        clf = LogisticRegression(
            C=float(p.get("C", 4.0)),
            class_weight="balanced",
            max_iter=int(p.get("max_iter", 2000)),
            random_state=int(p.get("seed", 42)),
        )
        return Pipeline([("features", features), ("clf", clf)])

    def _inputs(self, examples: list[dict]) -> list[str]:
        return [format_input(ex["text"], ex.get("context"), self.use_context, self.max_context_turns)
                for ex in examples]

    def fit(self, examples: list[dict]) -> "TfidfAttributeModel":
        self.pipeline = self._build()
        self.pipeline.fit(self._inputs(examples), [ex[self.label_field] for ex in examples])
        return self

    def predict(self, text: str, context: list[dict] | None = None) -> dict:
        return self.predict_batch([{"text": text, "context": context or []}])[0]

    def predict_batch(self, examples: list[dict]) -> list[dict]:
        if self.pipeline is None:
            raise RuntimeError("Model is not trained/loaded")
        proba = self.pipeline.predict_proba(self._inputs(examples))
        classes = list(self.pipeline.classes_)
        out = []
        for row in proba:
            i = int(row.argmax())
            out.append({"label": classes[i], "confidence": round(float(row[i]), 4)})
        return out

    def save(self, model_dir: str | Path) -> Path:
        import joblib

        d = resolve_path(model_dir)
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, d / MODEL_FILE)
        meta: dict[str, Any] = {"label_field": self.label_field, "params": self.params,
                                "classes": list(self.pipeline.classes_)}
        (d / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return d

    @classmethod
    def load(cls, model_dir: str | Path) -> "TfidfAttributeModel":
        import joblib

        d = resolve_path(model_dir)
        meta = json.loads((d / META_FILE).read_text(encoding="utf-8"))
        model = cls(meta["label_field"], meta.get("params"))
        model.pipeline = joblib.load(d / MODEL_FILE)
        return model
