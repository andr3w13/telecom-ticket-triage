"""CLI hooks for the classification module (to be wired into ``triage.cli`` by P1).

Suggested mapping::

    train-baseline        -> run_train_baseline()
    train-intent          -> run_train_intent()          # GPU / Colab
    analyze-classification-> run_error_analysis()
    bench-classification  -> run_benchmark_latency()     # transformer: Colab

Every hook takes config names relative to ``configs/`` (e.g.
``"models/intent_baseline"``) and an optional ``overrides`` dict applied on top
of each config (e.g. ``{"output_dir": "/content/drive/..."}``).
"""

from __future__ import annotations

from typing import Any

from triage.utils import load_config

BASELINE_CONFIGS = [
    "models/intent_baseline",
    "models/intent_baseline_svm",
    "models/sub_intent_baseline",
    "models/sub_intent_baseline_svm",
]
TRANSFORMER_CONFIGS = [
    "models/intent_transformer",
    "models/sub_intent_transformer",
]


def _load(name: str, overrides: dict[str, Any] | None) -> dict[str, Any]:
    cfg = load_config(name)
    cfg.update(overrides or {})
    return cfg


def _print_result(name: str, report: dict[str, Any]) -> None:
    m = report["metrics"]
    val = report.get("val_metrics") or {}
    val_f1 = f"{val['macro_f1']:.4f}" if "macro_f1" in val else "-"
    print(
        f"[{name}] {report['split']}: macro_f1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} "
        f"(val macro_f1={val_f1}, n={m['n']})"
    )


def run_train_baseline(config_names: list[str] | None = None, overrides: dict[str, Any] | None = None) -> dict:
    """Train TF-IDF baselines (CPU, seconds to minutes)."""
    from triage.classification.train import train_baseline

    results = {}
    for name in config_names or BASELINE_CONFIGS:
        results[name] = train_baseline(_load(name, overrides))
        _print_result(name, results[name])
    return results


def run_train_intent(config_names: list[str] | None = None, overrides: dict[str, Any] | None = None) -> dict:
    """Fine-tune transformers for intent and sub-intent (GPU required in practice)."""
    from triage.classification.train import train_transformer

    results = {}
    for name in config_names or TRANSFORMER_CONFIGS:
        results[name] = train_transformer(_load(name, overrides))
        _print_result(name, results[name])
    return results


def run_error_analysis(
    config_names: list[str] | None = None, split: str = "test", overrides: dict[str, Any] | None = None
) -> dict:
    """Recompute confusion matrix / errors CSV / per-class report for saved models."""
    from triage.classification.analysis import run_error_analysis_for_config

    results = {}
    for name in config_names or BASELINE_CONFIGS + TRANSFORMER_CONFIGS:
        results[name] = run_error_analysis_for_config(_load(name, overrides), split=split)
        print(f"[{name}] {split}: macro_f1={results[name]['macro_f1']:.4f} -> {results[name]['errors_csv']}")
    return results


def run_eval_hierarchy(
    intent_config: str = "models/intent_transformer",
    sub_intent_config: str = "models/sub_intent_transformer",
    split: str = "test",
    overrides: dict[str, Any] | None = None,
) -> dict:
    """Flat vs intent-restricted sub-intent macro-F1 (see analysis.evaluate_hierarchical)."""
    from triage.classification.analysis import evaluate_hierarchical
    from triage.classification.data import load_splits

    intent_cfg = _load(intent_config, overrides)
    sub_cfg = _load(sub_intent_config, overrides)
    records = load_splits(sub_cfg)[split]
    result = evaluate_hierarchical(intent_cfg["output_dir"], sub_cfg["output_dir"], records)
    print(result)
    return result


def run_benchmark_latency(
    config_names: list[str] | None = None,
    n_runs: int = 200,
    device: str = "cpu",
    num_threads: int | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict:
    """p50/p95 single-message latency on CPU; writes ``reports/metrics/latency_<name>.json``."""
    from pathlib import Path

    from triage.classification.analysis import benchmark_latency
    from triage.classification.data import load_splits

    results = {}
    for name in config_names or ["models/intent_baseline", "models/intent_transformer"]:
        cfg = _load(name, overrides)
        splits = load_splits(cfg)
        records = splits["test"] or splits["val"]
        texts = [r.get("text", "") for r in records]
        contexts = [r.get("context") or [] for r in records]
        stem = Path(cfg["metrics_path"]).stem
        out = str(Path(cfg["metrics_path"]).with_name(f"latency_{stem}.json"))
        results[name] = benchmark_latency(
            cfg["output_dir"], texts, contexts, n_runs=n_runs, device=device,
            num_threads=num_threads, output_path=out,
        )
        r = results[name]
        print(f"[{name}] {device}: p50={r['p50_ms']} ms, p95={r['p95_ms']} ms")
    return results


def run_summary(metrics_dir: str = "reports/metrics") -> list[dict]:
    """Print a table of all classification metrics files."""
    from triage.classification.evaluate import summarize_metrics

    rows = summarize_metrics(metrics_dir)
    header = f"{'file':40} {'task':12} {'model':28} {'split':5} {'macro_f1':>8} {'acc':>7} {'val_f1':>7}"
    print(header)
    for r in rows:
        print(
            f"{r['file']:40} {str(r['task']):12} {str(r['model']):28} {str(r['split']):5} "
            f"{r['macro_f1']:>8} {r['accuracy']:>7} {str(r['val_macro_f1']):>7}"
        )
    return rows
