"""Metrics, metric reports and error analysis shared by all classifiers.

Metrics file format (``reports/metrics/<task>_<model>.json``)::

    {"task", "model", "config", "seed", "git_commit", "split",
     "metrics": {"macro_f1", "accuracy", "per_class": {...}, ...},
     "labels": [...], "confusion_matrix": [[...]]}
"""

from __future__ import annotations

import csv
import json
import subprocess
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from triage.utils import ROOT


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def expected_calibration_error(confidences: list[float], correct: list[bool], n_bins: int = 10) -> float:
    """ECE: weighted gap between confidence and accuracy over confidence bins."""
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    if conf.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(conf[mask].mean() - corr[mask].mean())
    return float(ece)


def compute_metrics(
    y_true: list[str],
    y_pred: list[str],
    confidences: list[float] | None = None,
    train_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Macro-F1, accuracy, weighted-F1, per-class P/R/F1 and confusion matrix.

    Labels = union of true and predicted labels (sklearn default for macro-F1).
    ``unseen_labels`` lists gold labels that never appeared in train: the model
    cannot predict them, which lowers macro-F1 (worth mentioning in analysis).
    """
    labels = sorted(set(y_true) | set(y_pred))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    per_class = {
        lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
        for i, lab in enumerate(labels)
    }
    metrics: dict[str, Any] = {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "n": len(y_true),
        "per_class": per_class,
    }
    if confidences is not None:
        correct = [t == pr for t, pr in zip(y_true, y_pred)]
        metrics["ece"] = expected_calibration_error(confidences, correct)
        metrics["mean_confidence"] = float(np.mean(confidences)) if confidences else 0.0
    if train_labels is not None:
        seen = set(train_labels)
        metrics["unseen_labels"] = sorted({t for t in y_true if t not in seen})
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {"metrics": metrics, "labels": labels, "confusion_matrix": cm.tolist()}


def top_confusions(y_true: list[str], y_pred: list[str], n: int = 10) -> list[dict[str, Any]]:
    """Most frequent (true -> predicted) mistakes."""
    pairs = Counter((t, p) for t, p in zip(y_true, y_pred) if t != p)
    return [{"true": t, "pred": p, "count": c} for (t, p), c in pairs.most_common(n)]


def write_metrics_report(
    path: str | Path,
    cfg: dict[str, Any],
    model_name: str,
    split: str,
    result: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the metrics JSON in the team format and return it as a dict."""
    report = {
        "task": cfg.get("task"),
        "model": model_name,
        "config": cfg,
        "seed": cfg.get("seed", 42),
        "git_commit": git_commit(),
        "split": split,
        "metrics": result["metrics"],
        "labels": result["labels"],
        "confusion_matrix": result["confusion_matrix"],
    }
    if extra:
        report.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    return report


def plot_confusion_matrix(cm: list[list[int]], labels: list[str], path: str | Path, title: str = "") -> bool:
    """Save a row-normalized confusion matrix PNG. Returns False if matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.warn("matplotlib is not installed: confusion matrix figure skipped")
        return False

    arr = np.asarray(cm, dtype=float)
    row_sums = arr.sum(axis=1, keepdims=True)
    norm = np.divide(arr, row_sums, out=np.zeros_like(arr), where=row_sums > 0)
    size = max(6.0, 0.35 * len(labels) + 3)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title or "Confusion matrix (row-normalized)")
    if len(labels) <= 20:
        for i in range(len(labels)):
            for j in range(len(labels)):
                if arr[i, j] > 0:
                    color = "white" if norm[i, j] > 0.5 else "black"
                    ax.text(j, i, int(arr[i, j]), ha="center", va="center", fontsize=7, color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def write_errors_csv(
    path: str | Path,
    records: list[dict[str, Any]],
    y_true: list[str],
    y_pred: list[str],
    confidences: list[float],
    top_n: int = 100,
) -> int:
    """Save misclassified examples, most confident mistakes first. Returns #errors written."""
    rows = []
    for rec, t, p, c in zip(records, y_true, y_pred, confidences):
        if t == p:
            continue
        context = " || ".join(
            f"{turn.get('speaker', '')}: {turn.get('text', '')}" for turn in (rec.get("context") or [])
        )
        rows.append({
            "id": rec.get("id", ""),
            "text": rec.get("text", ""),
            "context": context,
            "true": t,
            "pred": p,
            "confidence": round(float(c), 4),
            "label_source": rec.get("label_source", ""),
            "error_category": "",  # fill in manually during error analysis
        })
    rows.sort(key=lambda r: r["confidence"], reverse=True)
    rows = rows[:top_n]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "text", "context", "true", "pred", "confidence", "label_source", "error_category"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def write_per_class_csv(path: str | Path, per_class: dict[str, dict[str, float]]) -> None:
    """Per-class report sorted from worst to best F1."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "precision", "recall", "f1", "support"])
        for label, m in sorted(per_class.items(), key=lambda kv: kv[1]["f1"]):
            writer.writerow([label, f"{m['precision']:.4f}", f"{m['recall']:.4f}", f"{m['f1']:.4f}", m["support"]])


def analyze_predictions(
    name: str,
    records: list[dict[str, Any]],
    y_true: list[str],
    y_pred: list[str],
    confidences: list[float],
    result: dict[str, Any],
    figures_dir: str | Path,
    errors_dir: str | Path,
    top_n: int = 100,
) -> dict[str, Any]:
    """Write error-analysis artifacts for one model/split.

    Produces ``<figures_dir>/cm_<name>.png``, ``<errors_dir>/<name>_errors.csv``
    and ``<errors_dir>/<name>_per_class.csv``. Returns paths and top confusions.
    """
    figures_dir, errors_dir = Path(figures_dir), Path(errors_dir)
    fig_path = figures_dir / f"cm_{name}.png"
    errors_path = errors_dir / f"{name}_errors.csv"
    per_class_path = errors_dir / f"{name}_per_class.csv"
    plotted = plot_confusion_matrix(result["confusion_matrix"], result["labels"], fig_path, title=name)
    n_errors = write_errors_csv(errors_path, records, y_true, y_pred, confidences, top_n=top_n)
    write_per_class_csv(per_class_path, result["metrics"]["per_class"])
    return {
        "confusion_matrix_png": str(fig_path) if plotted else None,
        "errors_csv": str(errors_path),
        "per_class_csv": str(per_class_path),
        "n_errors_written": n_errors,
        "top_confusions": top_confusions(y_true, y_pred),
    }


def summarize_metrics(metrics_dir: str | Path = "reports/metrics") -> list[dict[str, Any]]:
    """Collect classification metrics files into rows for a summary table."""
    metrics_dir = Path(metrics_dir)
    if not metrics_dir.is_absolute():
        metrics_dir = ROOT / metrics_dir
    rows = []
    for path in sorted(metrics_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        m = data.get("metrics")
        if not isinstance(m, dict) or "macro_f1" not in m:
            continue
        val = (data.get("val_metrics") or {})
        rows.append({
            "file": path.name,
            "task": data.get("task"),
            "model": data.get("model"),
            "split": data.get("split"),
            "macro_f1": round(m["macro_f1"], 4),
            "accuracy": round(m.get("accuracy", 0.0), 4),
            "val_macro_f1": round(val["macro_f1"], 4) if "macro_f1" in val else None,
            "n": m.get("n"),
        })
    return rows
