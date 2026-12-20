"""NER training (HF Trainer, token classification) and evaluation entry points.

Heavy work runs in Colab (``notebooks/20_p3_ner_attributes.ipynb``).
Locally only the rules backend can be evaluated (``run_eval_ner``).

CLI hooks (to be wired into ``triage.cli`` by P1):
    train-ner  -> run_train_ner()
    eval-ner   -> run_eval_ner(backend=...)
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from triage.ner.bio import align_labels_with_tokens, build_label_list, spans_to_bio
from triage.ner.data import load_split, read_jsonl, resolve_path, write_metrics
from triage.ner.metrics import evaluate_spans, seqeval_report
from triage.utils import load_config, set_seed

logger = logging.getLogger(__name__)

DEFAULT_ENTITY_TYPES = ["SERVICE", "DEVICE", "TIME_PERIOD", "LOCATION", "AMOUNT", "NETWORK_TECH", "PLAN"]


def model_tag(cfg: dict, backend: str) -> str:
    """Name used in ``reports/metrics/ner_<tag>.json``."""
    if backend == "model":
        return cfg.get("model_tag") or cfg.get("model_name", "transformer").split("/")[-1]
    return backend


# --------------------------------------------------------------------------- data prep
def encode_examples(
    examples: list[dict],
    tokenizer,
    label2id: dict[str, int],
    max_length: int,
    label_all_subwords: bool = False,
) -> list[dict]:
    """Turn labeled examples into tokenized features with aligned label ids."""
    features = []
    for ex in examples:
        words, tags = spans_to_bio(ex["text"], ex.get("entities", []))
        if not words:
            continue
        enc = tokenizer([w.text for w in words], is_split_into_words=True,
                        truncation=True, max_length=max_length)
        word_label_ids = [label2id.get(t, 0) for t in tags]  # unknown types -> "O"
        enc["labels"] = align_labels_with_tokens(enc.word_ids(), word_label_ids, label_all_subwords)
        features.append(dict(enc))
    return features


def _build_compute_metrics(id2label: dict[int, str]):
    import numpy as np

    def compute_metrics(eval_pred) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        y_true, y_pred = [], []
        for p_row, l_row in zip(preds, labels):
            t, p = [], []
            for p_id, l_id in zip(p_row, l_row):
                if l_id == -100:
                    continue
                t.append(id2label[int(l_id)])
                p.append(id2label[int(p_id)])
            y_true.append(t)
            y_pred.append(p)
        rep = seqeval_report(y_true, y_pred)
        return {"precision": rep["precision"], "recall": rep["recall"], "f1": rep["f1"]}

    return compute_metrics


def _training_args(cfg: dict, output_dir: Path, use_fp16: bool, n_train: int):
    import inspect
    import math

    from transformers import TrainingArguments

    batch_size = int(cfg.get("batch_size", 16))
    epochs = float(cfg.get("epochs", 8))
    # transformers 5.x removed warmup_ratio: pass warmup as steps (works in 4.x and 5.x)
    warmup_steps = int(float(cfg.get("warmup_ratio", 0.1)) * math.ceil(n_train / batch_size) * epochs)

    kwargs: dict[str, Any] = dict(
        output_dir=str(output_dir / "checkpoints"),
        learning_rate=float(cfg.get("lr", 5e-5)),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        num_train_epochs=epochs,
        weight_decay=float(cfg.get("weight_decay", 0.01)),
        warmup_steps=warmup_steps,
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=50,
        fp16=use_fp16,
        report_to="none",
        seed=int(cfg.get("seed", 42)),
    )
    # transformers >= 4.41 renamed evaluation_strategy -> eval_strategy (old name removed in 5.x)
    params = inspect.signature(TrainingArguments.__init__).parameters
    key = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
    return TrainingArguments(**{key: "epoch"}, **kwargs)


# --------------------------------------------------------------------------- training
def train_ner(cfg: dict) -> dict:
    """Fine-tune a token-classification model on ``train``, select by ``val`` F1.

    Saves the model + tokenizer + ``ner_meta.json`` to ``cfg["model_dir"]`` and
    writes ``reports/metrics/ner_<tag>.json`` (test metrics, val in ``val_metrics``).
    Returns the metrics dict.
    """
    import torch
    from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                              DataCollatorForTokenClassification, Trainer)

    from triage.ner.model import META_FILE, needs_prefix_space

    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    try:
        from transformers import set_seed as hf_set_seed

        hf_set_seed(seed)
    except ImportError:
        pass

    model_name = cfg["model_name"]
    output_dir = resolve_path(cfg.get("model_dir", f"models/ner/{model_name.split('/')[-1]}"))
    entity_types = cfg.get("entity_types", DEFAULT_ENTITY_TYPES)
    label_list = build_label_list(entity_types)
    label2id = {l: i for i, l in enumerate(label_list)}
    id2label = {i: l for l, i in label2id.items()}
    max_length = int(cfg.get("max_length", 256))

    train_ex = load_split(cfg.get("data_dir", "data/processed"), "train")
    val_ex = load_split(cfg.get("data_dir", "data/processed"), "val")

    tok_kwargs = {"add_prefix_space": True} if needs_prefix_space(model_name) else {}
    tokenizer = AutoTokenizer.from_pretrained(model_name, **tok_kwargs)
    label_all = bool(cfg.get("label_all_subwords", False))
    train_ds = encode_examples(train_ex, tokenizer, label2id, max_length, label_all)
    val_ds = encode_examples(val_ex, tokenizer, label2id, max_length, label_all)
    logger.info("NER features: train=%d val=%d", len(train_ds), len(val_ds))

    model = AutoModelForTokenClassification.from_pretrained(
        model_name, num_labels=len(label_list), id2label=id2label, label2id=label2id
    )
    fp16_cfg = cfg.get("fp16", "auto")
    use_fp16 = torch.cuda.is_available() if fp16_cfg == "auto" else bool(fp16_cfg)

    trainer = Trainer(
        model=model,
        args=_training_args(cfg, output_dir, use_fp16, len(train_ds)),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=_build_compute_metrics(id2label),
    )
    t0 = time.time()
    trainer.train()
    train_seconds = time.time() - t0

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    (output_dir / META_FILE).write_text(json.dumps({
        "model_name": model_name, "max_length": max_length, "labels": label_list,
        "entity_types": entity_types, "seed": seed,
    }, indent=2), encoding="utf-8")

    # Final evaluation through the same code path as rules / GLiNER (char spans -> seqeval).
    eval_cfg = dict(cfg, backend="model", model_dir=str(output_dir), fallback_to_rules=False)
    metrics = run_eval_ner(eval_cfg, backend="model",
                           extra={"train_seconds": round(train_seconds, 1)})
    metrics["train_seconds"] = round(train_seconds, 1)
    return metrics


# --------------------------------------------------------------------------- evaluation
def _measure_latency(tagger, texts: list[str], n: int = 100) -> dict[str, float]:
    """Single-message latency (ms) on up to n texts: p50 / p95."""
    import statistics

    sample = texts[:n]
    if not sample:
        return {}
    times = []
    for t in sample:
        t0 = time.perf_counter()
        tagger.predict(t)
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    p95 = times[min(len(times) - 1, int(round(0.95 * (len(times) - 1))))]
    return {"p50_ms": round(statistics.median(times), 2), "p95_ms": round(p95, 2), "n": len(sample)}


def run_eval_ner(
    cfg: dict | None = None,
    backend: str | None = None,
    splits: tuple[str, ...] = ("val", "test"),
    data_path: str | None = None,
    write: bool = True,
    extra: dict | None = None,
) -> dict:
    """Evaluate a NER backend (rules | model | gliner) with strict seqeval.

    - by default evaluates ``val`` and ``test`` from ``cfg["data_dir"]`` and
      writes ``reports/metrics/ner_<tag>.json`` (``split="test"``; val metrics
      are stored under ``val_metrics``);
    - ``data_path`` evaluates a single JSONL file instead (e.g. the test
      fixture); nothing is written in that case unless ``write`` is forced.
    """
    from triage.ner.tagger import NERTagger

    cfg = dict(cfg or load_config("models/ner"))
    backend = backend or cfg.get("backend", "rules")
    cfg["backend"] = backend
    if backend != "rules":
        cfg.setdefault("fallback_to_rules", False)
    tagger = NERTagger.load(cfg)

    def _eval(examples: list[dict]) -> dict:
        texts = [ex["text"] for ex in examples]
        preds = tagger.predict_batch(texts)
        res = evaluate_spans(texts, [ex.get("entities", []) for ex in examples], preds)
        res["latency"] = _measure_latency(tagger, texts)
        return res

    if data_path:
        metrics = _eval(read_jsonl(data_path))
        if write and cfg.get("metrics_path"):
            write_metrics(cfg["metrics_path"], "ner", model_tag(cfg, backend), cfg,
                          Path(data_path).name, metrics, seed=int(cfg.get("seed", 42)), extra=extra)
        return metrics

    results: dict[str, dict] = {}
    for split in splits:
        try:
            results[split] = _eval(load_split(cfg.get("data_dir", "data/processed"), split))
        except FileNotFoundError as exc:
            logger.warning("%s", exc)
    if not results:
        raise FileNotFoundError("No evaluation splits found in " + str(cfg.get("data_dir")))

    main_split = "test" if "test" in results else next(iter(results))
    if write:
        out = Path(cfg.get("metrics_dir", "reports/metrics")) / f"ner_{model_tag(cfg, backend)}.json"
        extra_all = {f"{s}_metrics": m for s, m in results.items() if s != main_split}
        extra_all.update(extra or {})
        write_metrics(out, "ner", model_tag(cfg, backend), cfg, main_split, results[main_split],
                      seed=int(cfg.get("seed", 42)), extra=extra_all)
    return results[main_split] | {f"{s}_metrics": m for s, m in results.items() if s != main_split}


def run_train_ner(config_name: str = "models/ner") -> dict:
    """CLI hook for ``train-ner``: fine-tune the transformer NER from config."""
    return train_ner(load_config(config_name))
