"""Training / evaluation entry points for sentiment and urgency.

- ``train_tfidf_baselines(cfg)`` — TF-IDF + LogReg for both heads (CPU, runs locally);
- ``run_train_attributes(model="transformer")`` — calls P2's universal trainer
  ``triage.classification.train.train_transformer`` with
  ``configs/models/{sentiment,urgency}_transformer.yaml`` (Colab, GPU);
- ``run_attributes_ablation(...)`` — urgency with vs without rule signals.

CLI hooks (to be wired into ``triage.cli`` by P1):
    train-attributes            -> run_train_attributes(model="tfidf")
    train-attributes --model transformer -> run_train_attributes(model="transformer")
    eval-attributes             -> run_attributes_ablation()
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from triage.attributes.baseline import TfidfAttributeModel
from triage.attributes.rules import UrgencyRules, load_rules
from triage.ner.data import load_split, read_jsonl, write_metrics
from triage.utils import load_config, set_seed

logger = logging.getLogger(__name__)

TASK_LABELS = {
    "sentiment": ["negative", "neutral", "positive"],
    "urgency": ["low", "medium", "high", "critical"],
}


def classification_metrics(gold: list[str], pred: list[str], labels: list[str]) -> dict[str, Any]:
    """macro-F1 (main metric), accuracy, per-class P/R/F1 and confusion matrix."""
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=labels, zero_division=0)
    return {
        "macro_f1": float(f1_score(gold, pred, labels=labels, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(gold, pred)) if gold else 0.0,
        "n": len(gold),
        "per_class": {
            lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, lab in enumerate(labels)
        },
        "confusion_matrix": {"labels": labels,
                             "matrix": confusion_matrix(gold, pred, labels=labels).tolist()},
    }


def apply_urgency_rules(
    examples: list[dict],
    urgency_preds: list[str],
    sentiment_labels: list[str],
    rules: UrgencyRules,
    mode: str = "raise",
) -> tuple[list[str], dict[str, int]]:
    """Apply rule signals to a list of urgency predictions. Returns (new preds, fire counts)."""
    out, fired = [], {}
    for ex, level, sent in zip(examples, urgency_preds, sentiment_labels):
        new, hits = rules.apply(ex["text"], level, sent, mode=mode)
        for h in hits:
            fired[h.name] = fired.get(h.name, 0) + 1
        out.append(new)
    return out, fired


def urgency_ablation(
    examples: list[dict],
    base_preds: list[str],
    sentiment_labels: list[str],
    rules: UrgencyRules,
    mode: str = "raise",
) -> dict[str, Any]:
    """Compare urgency macro-F1 without rules vs with rules on the same predictions."""
    labels = TASK_LABELS["urgency"]
    gold = [ex["urgency"] for ex in examples]
    with_rules, fired = apply_urgency_rules(examples, base_preds, sentiment_labels, rules, mode)
    without = classification_metrics(gold, base_preds, labels)
    withr = classification_metrics(gold, with_rules, labels)
    changed = [i for i, (a, b) in enumerate(zip(base_preds, with_rules)) if a != b]
    fixed = sum(1 for i in changed if with_rules[i] == gold[i])
    broken = sum(1 for i in changed if base_preds[i] == gold[i])
    return {
        "without_rules": without,
        "with_rules": withr,
        "delta_macro_f1": withr["macro_f1"] - without["macro_f1"],
        "n_changed": len(changed),
        "n_fixed": fixed,
        "n_broken": broken,
        "signals_fired": fired,
    }


def _examples(cfg: dict, split: str, data_path: str | None) -> list[dict]:
    if data_path:
        return [ex for ex in read_jsonl(data_path) if ex.get("split") == split]
    return load_split(cfg.get("data_dir", "data/processed"), split)


def train_tfidf_baselines(
    cfg: dict | None = None,
    data_path: str | None = None,
    write: bool = True,
) -> dict[str, Any]:
    """Train TF-IDF + LogReg for sentiment and urgency, evaluate on val and test.

    ``data_path``: a single JSONL with a ``split`` field (used by tests with the
    fixture); default is ``<data_dir>/{train,val,test}.jsonl``.
    Writes models to ``<model_root>/<task>_tfidf_logreg`` and metrics to
    ``reports/metrics/<task>_tfidf_logreg.json``; urgency metrics include the
    rules ablation (``rules_ablation``).
    """
    cfg = dict(cfg or load_config("models/attributes"))
    base = dict(cfg.get("baseline") or {})
    seed = int(base.get("seed", 42))
    set_seed(seed)
    data_cfg = {"data_dir": base.get("data_dir", "data/processed")}

    train = _examples(data_cfg, "train", data_path)
    evals = {}
    for split in ("val", "test"):
        try:
            evals[split] = _examples(data_cfg, split, data_path)
        except FileNotFoundError as exc:
            logger.warning("%s", exc)

    rules_cfg = cfg.get("urgency_rules") or {}
    rules = UrgencyRules(load_rules(cfg.get("rules_path", "configs/attribute_rules.yaml")))
    results: dict[str, Any] = {}
    sentiment_preds: dict[str, list[str]] = {}

    for task in ("sentiment", "urgency"):  # sentiment first: repeat_contact rule uses it
        params = dict(base.get(task) or {}, seed=seed)
        model = TfidfAttributeModel(task, params).fit(train)
        per_split: dict[str, Any] = {}
        for split, examples in evals.items():
            if not examples:
                continue
            preds = [p["label"] for p in model.predict_batch(examples)]
            per_split[split] = classification_metrics(
                [ex[task] for ex in examples], preds, TASK_LABELS[task])
            if task == "sentiment":
                sentiment_preds[split] = preds
            else:
                per_split[split]["rules_ablation"] = urgency_ablation(
                    examples, preds, sentiment_preds.get(split, ["neutral"] * len(preds)),
                    rules, mode=rules_cfg.get("mode", "raise"))
        results[task] = per_split
        if write:
            model.save(Path(base.get("model_root", "models/attributes")) / f"{task}_tfidf_logreg")
            main = "test" if "test" in per_split else next(iter(per_split), None)
            if main is not None:
                write_metrics(
                    Path(base.get("metrics_dir", "reports/metrics")) / f"{task}_tfidf_logreg.json",
                    task, "tfidf_logreg", {"baseline": base, "params": params,
                                           "urgency_rules": rules_cfg}, main, per_split[main],
                    seed=seed, extra={f"{s}_metrics": m for s, m in per_split.items() if s != main},
                )
    return results


def evaluate_predictor_on(predictor, examples: list[dict]) -> dict[str, Any]:
    """Evaluate an ``AttributesPredictor`` on labeled examples (both heads)."""
    preds = [predictor.predict(ex["text"], ex.get("context")) for ex in examples]
    return {
        task: classification_metrics([ex[task] for ex in examples],
                                     [p[task]["label"] for p in preds], TASK_LABELS[task])
        for task in ("sentiment", "urgency")
    }


def run_attributes_ablation(
    config_name: str = "models/attributes",
    split: str = "test",
    data_path: str | None = None,
    write: bool = True,
    cfg_overrides: dict | None = None,
) -> dict[str, Any]:
    """Evaluate the configured AttributesPredictor with urgency rules on vs off.

    Writes ``reports/metrics/urgency_<backend>_rules_ablation.json``.
    ``cfg_overrides`` lets the notebook switch backends without editing YAML,
    e.g. ``{"urgency": {"backend": "transformer", "model_dir": "..."}}``.
    """
    from triage.attributes.predictor import AttributesPredictor

    cfg = load_config(config_name)
    for k, v in (cfg_overrides or {}).items():
        cfg[k] = v
    examples = _examples({"data_dir": (cfg.get("baseline") or {}).get("data_dir", "data/processed")},
                         split, data_path)

    off = AttributesPredictor.load(dict(cfg, urgency_rules={**(cfg.get("urgency_rules") or {}), "enabled": False}))
    outputs = [off.predict(ex["text"], ex.get("context")) for ex in examples]
    sentiments = [o["sentiment"]["label"] for o in outputs]
    base_preds = [o["urgency"]["label"] for o in outputs]
    rules = UrgencyRules(load_rules(cfg.get("rules_path", "configs/attribute_rules.yaml")))
    result = urgency_ablation(examples, base_preds, sentiments, rules,
                              mode=(cfg.get("urgency_rules") or {}).get("mode", "raise"))
    backend = off.backends["urgency"]
    if backend == "rules":
        logger.warning("Urgency backend is 'rules': signals are part of the fallback itself, "
                       "so 'without_rules' is not a clean baseline. Train tfidf/transformer first.")
    if write:
        write_metrics(
            Path((cfg.get("baseline") or {}).get("metrics_dir", "reports/metrics"))
            / f"urgency_{backend}_rules_ablation.json",
            "urgency", f"{backend}+rules_ablation", cfg, split, result["with_rules"],
            extra={"ablation": result},
        )
    return result


def run_train_attributes(model: str = "tfidf") -> dict[str, Any]:
    """CLI hook for ``train-attributes``.

    ``tfidf``: local sklearn baselines. ``transformer``: P2's trainer with
    ``configs/models/{sentiment,urgency}_transformer.yaml`` (needs GPU / Colab).
    """
    if model == "tfidf":
        return train_tfidf_baselines()
    if model == "transformer":
        from triage.classification.train import train_transformer  # P2, lazy

        return {task: train_transformer(load_config(f"models/{task}_transformer"))
                for task in ("sentiment", "urgency")}
    raise ValueError(f"Unknown model {model!r}; expected 'tfidf' or 'transformer'")
