"""Training entry points: TF-IDF baseline and HF transformer.

Both functions are generic over the target field (``cfg["label_field"]``), so
P3 reuses them for sentiment/urgency with their own configs.

Config schema (``configs/models/<task>_<model>.yaml``)::

    task: intent                # intent | sub_intent | sentiment | urgency
    label_field: intent
    label_prefix_field: null    # "intent" for flat sub-intent labels "intent/sub_intent"
    model_type: tfidf_logreg    # tfidf_logreg | tfidf_svm | transformer
    model_name: tfidf_logreg    # HF model id for transformers
    use_context: true
    max_context_turns: 3
    max_length: 256
    epochs / lr / batch_size    # transformer only
    seed: 42
    data_dir: data/processed    # or data_path: one jsonl with a "split" field
    output_dir: models/<name>
    metrics_path: reports/metrics/<name>.json
    figures_dir: reports/figures
    errors_dir: reports/errors

Both return the metrics report dict (also written to ``metrics_path``).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from triage.classification.data import load_splits, prepare, resolve_path
from triage.classification.evaluate import analyze_predictions, compute_metrics, write_metrics_report
from triage.classification.predictor import META_FILE, SKLEARN_FILE, TextClassifier
from triage.utils import set_seed

BASELINE_TYPES = ("tfidf_logreg", "tfidf_svm")


# --------------------------------------------------------------------------- utils
def _report_name(cfg: dict[str, Any]) -> str:
    return Path(cfg["metrics_path"]).stem


def labels_distribution(labels: list[str]) -> dict[str, int]:
    values, counts = np.unique(labels, return_counts=True)
    return {str(v): int(c) for v, c in zip(values, counts)}


def write_meta(output_dir: Path, cfg: dict[str, Any], labels: list[str], **extra: Any) -> None:
    meta = {
        "task": cfg.get("task"),
        "label_field": cfg.get("label_field"),
        "label_prefix_field": cfg.get("label_prefix_field"),
        "model_type": cfg["model_type"],
        "model_name": cfg.get("model_name"),
        "use_context": bool(cfg.get("use_context", True)),
        "max_context_turns": int(cfg.get("max_context_turns", 3)),
        "max_length": int(cfg.get("max_length", 256)),
        "labels": labels,
        "seed": cfg.get("seed", 42),
    }
    meta.update(extra)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / META_FILE).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def predict_records(clf: TextClassifier, records: list[dict[str, Any]]) -> tuple[list[str], list[float]]:
    """Predicted labels and confidences for labeled records (uses record context)."""
    preds = clf.predict_batch([r.get("text", "") for r in records], [r.get("context") or [] for r in records])
    return [p["label"] for p in preds], [p["confidence"] for p in preds]


def evaluate_and_report(
    cfg: dict[str, Any], model_dir: Path, data: dict[str, tuple], extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Evaluate a saved model on val and test, run error analysis, write metrics JSON.

    The main reported split is ``test`` (gold); if it is empty, ``val`` is used.
    ``data`` maps split -> (records, inputs, labels) from ``prepare``.
    """
    clf = TextClassifier.load(str(model_dir), device=cfg.get("eval_device"))
    train_labels = data["train"][2]
    results: dict[str, dict] = {}
    analysis = None
    main_split = "test" if data["test"][0] else "val"
    for split in ("val", "test"):
        records, _, y_true = data[split]
        if not records:
            continue
        y_pred, conf = predict_records(clf, records)
        results[split] = compute_metrics(y_true, y_pred, conf, train_labels=train_labels)
        if split == main_split:
            analysis = analyze_predictions(
                _report_name(cfg),
                records,
                y_true,
                y_pred,
                conf,
                results[split],
                figures_dir=resolve_path(cfg.get("figures_dir", "reports/figures")),
                errors_dir=resolve_path(cfg.get("errors_dir", "reports/errors")),
            )
    if main_split not in results:
        raise ValueError("Both val and test splits are empty: nothing to evaluate")

    report_extra = {
        "train_size": len(data["train"][0]),
        "train_label_distribution": labels_distribution(train_labels),
        "val_metrics": results.get("val", {}).get("metrics"),
        "analysis": analysis,
    }
    report_extra.update(extra or {})
    return write_metrics_report(
        resolve_path(cfg["metrics_path"]),
        cfg,
        model_name=str(cfg.get("model_name") or cfg["model_type"]),
        split=main_split,
        result=results[main_split],
        extra=report_extra,
    )


# ------------------------------------------------------------------------ baseline
def build_baseline_pipeline(cfg: dict[str, Any], C: float):
    """TF-IDF (word 1-2 grams + char_wb 2-5 grams) + linear classifier with balanced class weights."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.svm import LinearSVC

    tfidf = cfg.get("tfidf", {})
    features = FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word",
            ngram_range=tuple(tfidf.get("word_ngram_range", [1, 2])),
            min_df=tfidf.get("min_df", 1),
            max_features=tfidf.get("word_max_features", 50000),
            sublinear_tf=True,
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=tuple(tfidf.get("char_ngram_range", [2, 5])),
            min_df=tfidf.get("min_df", 1),
            max_features=tfidf.get("char_max_features", 100000),
            sublinear_tf=True,
        )),
    ])
    seed = cfg.get("seed", 42)
    if cfg["model_type"] == "tfidf_logreg":
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=seed)
    elif cfg["model_type"] == "tfidf_svm":
        clf = LinearSVC(C=C, class_weight="balanced", random_state=seed)
    else:
        raise ValueError(f"Unknown baseline model_type: {cfg['model_type']}")
    return Pipeline([("features", features), ("clf", clf)])


def train_baseline(cfg: dict[str, Any]) -> dict[str, Any]:
    """Train a TF-IDF baseline, pick C on val macro-F1, save model + metrics."""
    import joblib
    from sklearn.metrics import f1_score

    cfg = copy.deepcopy(cfg)
    if cfg["model_type"] not in BASELINE_TYPES:
        raise ValueError(f"train_baseline expects model_type in {BASELINE_TYPES}, got {cfg['model_type']}")
    set_seed(cfg.get("seed", 42))

    splits = load_splits(cfg)
    data = {s: prepare(recs, cfg) for s, recs in splits.items()}
    _, x_train, y_train = data["train"]
    _, x_val, y_val = data["val"]
    if len(set(y_train)) < 2:
        raise ValueError("Need at least 2 classes in train")

    # Model selection on val only (test is never used for tuning).
    grid = cfg.get("C_grid") or [cfg.get("C", 1.0)]
    selection = []
    best_c, best_f1 = grid[0], -1.0
    if x_val and len(grid) > 1:
        for C in grid:
            pipe = build_baseline_pipeline(cfg, C).fit(x_train, y_train)
            f1 = float(f1_score(y_val, pipe.predict(x_val), average="macro", zero_division=0))
            selection.append({"C": C, "val_macro_f1": f1})
            if f1 > best_f1:
                best_c, best_f1 = C, f1

    pipe = build_baseline_pipeline(cfg, best_c).fit(x_train, y_train)
    output_dir = resolve_path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, output_dir / SKLEARN_FILE)
    write_meta(output_dir, cfg, [str(c) for c in pipe.classes_], C=best_c)

    return evaluate_and_report(cfg, output_dir, data, extra={"model_selection": {"best_C": best_c, "grid": selection}})


# --------------------------------------------------------------------- transformer
def train_transformer(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fine-tune an HF encoder (weighted loss, early stopping on val macro-F1), save best model + metrics.

    Heavy: run in Colab on GPU (see notebooks/10_p2_intent_training.ipynb).
    """
    from triage.classification.hf_trainer import fit_transformer  # lazy: needs torch/transformers

    cfg = copy.deepcopy(cfg)
    if cfg.get("model_type") != "transformer":
        raise ValueError("train_transformer expects model_type: transformer")
    set_seed(cfg.get("seed", 42))

    splits = load_splits(cfg)
    data = {s: prepare(recs, cfg) for s, recs in splits.items()}
    if not data["val"][0]:
        raise ValueError("Transformer training needs a non-empty val split (early stopping)")

    output_dir = resolve_path(cfg["output_dir"])
    train_info = fit_transformer(cfg, data, output_dir)
    write_meta(output_dir, cfg, train_info["labels"], temperature=train_info["temperature"])
    return evaluate_and_report(cfg, output_dir, data, extra={"training": train_info})


def train_from_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Dispatch by ``model_type``."""
    if cfg["model_type"] == "transformer":
        return train_transformer(cfg)
    return train_baseline(cfg)
