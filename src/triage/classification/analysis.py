"""Post-training analysis: error analysis of a saved model, hierarchical
sub-intent evaluation and CPU latency benchmark.

Everything here works for both baseline and transformer models via
``TextClassifier``. For transformers run it in Colab (latency is measured
with ``device="cpu"`` to match the demo, which runs on CPU).
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from triage.classification.data import FLAT_SEPARATOR, get_label, load_splits, prepare, resolve_path
from triage.classification.evaluate import analyze_predictions, compute_metrics
from triage.classification.predictor import TextClassifier, sub_intent_from_proba
from triage.classification.train import predict_records


def run_error_analysis_for_config(cfg: dict[str, Any], split: str = "test", top_n: int = 100) -> dict[str, Any]:
    """Load the model from ``cfg["output_dir"]`` and redo error analysis on ``split``.

    Training already does this once; use it again e.g. after copying a model
    from Google Drive. Writes figure/CSVs into ``figures_dir``/``errors_dir``.
    """
    splits = load_splits(cfg)
    records, _, y_true = prepare(splits[split], cfg)
    if not records:
        raise ValueError(f"Split '{split}' is empty")
    clf = TextClassifier.load(cfg["output_dir"], device=cfg.get("eval_device"))
    y_pred, conf = predict_records(clf, records)
    result = compute_metrics(y_true, y_pred, conf, train_labels=clf.labels)
    name = f"{Path(cfg['metrics_path']).stem}_{split}"
    analysis = analyze_predictions(
        name, records, y_true, y_pred, conf, result,
        figures_dir=resolve_path(cfg.get("figures_dir", "reports/figures")),
        errors_dir=resolve_path(cfg.get("errors_dir", "reports/errors")),
        top_n=top_n,
    )
    return {"macro_f1": result["metrics"]["macro_f1"], "accuracy": result["metrics"]["accuracy"], **analysis}


def evaluate_hierarchical(
    intent_model_dir: str,
    sub_intent_model_dir: str,
    records: list[dict[str, Any]],
    device: str | None = None,
) -> dict[str, Any]:
    """Compare ways to get sub-intent from the flat ``intent/sub_intent`` model.

    * ``flat``: plain argmax over all flat labels;
    * ``restricted_pred_intent``: argmax among sub-intents of the PREDICTED intent
      (what the pipeline does);
    * ``restricted_gold_intent``: same with the GOLD intent (upper bound, shows
      how much sub-intent errors come from intent errors).

    Also reports intent macro-F1 of the intent model vs intent derived from the
    flat model (sum of probabilities per intent).
    """
    intent_clf = TextClassifier.load(intent_model_dir, device=device)
    sub_clf = TextClassifier.load(sub_intent_model_dir, device=device)
    sub_cfg = {"label_field": "sub_intent", "label_prefix_field": "intent"}
    records = [r for r in records if get_label(r, sub_cfg) is not None]
    texts = [r.get("text", "") for r in records]
    contexts = [r.get("context") or [] for r in records]

    gold_intent = [r["intent"] for r in records]
    gold_sub = [get_label(r, sub_cfg) for r in records]
    pred_intent = [p["label"] for p in intent_clf.predict_batch(texts, contexts)]
    probs = sub_clf.predict_proba_batch(texts, contexts)

    flat, by_pred, by_gold, intent_from_flat = [], [], [], []
    for row, p_int, g_int in zip(probs, pred_intent, gold_intent):
        proba = {lab: float(p) for lab, p in zip(sub_clf.labels, row)}
        flat.append(sub_intent_from_proba(proba)["full_label"])
        by_pred.append(sub_intent_from_proba(proba, p_int)["full_label"])
        by_gold.append(sub_intent_from_proba(proba, g_int)["full_label"])
        per_intent: dict[str, float] = {}
        for lab, p in proba.items():
            key = lab.split(FLAT_SEPARATOR, 1)[0]
            per_intent[key] = per_intent.get(key, 0.0) + p
        intent_from_flat.append(max(per_intent, key=per_intent.get))

    def f1(y_pred: list[str], y_true: list[str]) -> float:
        return round(compute_metrics(y_true, y_pred)["metrics"]["macro_f1"], 4)

    return {
        "n": len(records),
        "sub_intent_macro_f1": {
            "flat": f1(flat, gold_sub),
            "restricted_pred_intent": f1(by_pred, gold_sub),
            "restricted_gold_intent": f1(by_gold, gold_sub),
        },
        "intent_macro_f1": {
            "intent_model": f1(pred_intent, gold_intent),
            "derived_from_flat_sub_intent": f1(intent_from_flat, gold_intent),
        },
        "sub_intent_inconsistent_with_pred_intent": float(
            np.mean([not s.startswith(f"{i}{FLAT_SEPARATOR}") for s, i in zip(flat, pred_intent)])
        ) if records else 0.0,
    }


def benchmark_latency(
    model_dir: str,
    texts: list[str],
    contexts: list[list[dict] | None] | None = None,
    n_runs: int = 200,
    warmup: int = 10,
    device: str | None = "cpu",
    num_threads: int | None = None,
    output_path: str | None = None,
) -> dict[str, Any]:
    """Single-message latency (ms) of ``TextClassifier.predict``: p50/p95/mean.

    Messages are taken from ``texts`` in a loop (realistic lengths). Loading
    time is excluded. For transformers set ``device="cpu"`` (the demo runs on
    CPU); ``num_threads`` limits torch CPU threads.
    """
    if not texts:
        raise ValueError("texts must not be empty")
    torch_threads = None
    if num_threads is not None or device == "cpu":
        try:
            import torch

            if num_threads is not None:
                torch.set_num_threads(num_threads)
            torch_threads = torch.get_num_threads()
        except ImportError:
            pass

    clf = TextClassifier.load(model_dir, device=device)
    contexts = contexts or [None] * len(texts)
    for i in range(warmup):
        clf.predict(texts[i % len(texts)], contexts[i % len(texts)])
    times = []
    for i in range(n_runs):
        j = i % len(texts)
        t0 = time.perf_counter()
        clf.predict(texts[j], contexts[j])
        times.append((time.perf_counter() - t0) * 1000)

    arr = np.asarray(times)
    result = {
        "model_dir": str(model_dir),
        "model_type": clf.meta.get("model_type"),
        "model_name": clf.meta.get("model_name"),
        "task": clf.meta.get("task"),
        "device": device,
        "torch_threads": torch_threads,
        "cpu": platform.processor() or platform.machine(),
        "n_runs": n_runs,
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(arr.mean()), 2),
        "max_ms": round(float(arr.max()), 2),
    }
    if output_path:
        path = resolve_path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
