"""HF Trainer fine-tuning for sequence classification (GPU / Colab only).

This module imports torch and transformers at the top level, so it is imported
lazily from ``train.train_transformer`` and never from tests.

What it does:
* tokenizes inputs built by ``features.build_input`` with left truncation
  (old context is cut first, the current message is kept);
* weighted cross-entropy (class weights from train label frequencies);
* evaluation every epoch, early stopping and best-model selection by val macro-F1;
* temperature scaling on val logits for better-calibrated confidences;
* saves the best model + tokenizer to ``output_dir`` and removes checkpoints.
"""

from __future__ import annotations

import inspect
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from transformers import set_seed as hf_set_seed


class EncodedDataset(Dataset):
    def __init__(self, encodings: dict[str, list], labels: list[int]) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


class WeightedTrainer(Trainer):
    """Trainer with class-weighted cross-entropy (keep gradient_accumulation_steps=1)."""

    def __init__(self, *args: Any, class_weights: torch.Tensor | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):  # noqa: D102
        labels = inputs["labels"]
        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
        logits = outputs.logits.float()
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss = torch.nn.functional.cross_entropy(logits, labels, weight=weight)
        return (loss, outputs) if return_outputs else loss


def class_weights(label_ids: list[int], n_labels: int, mode: str = "balanced", max_weight: float = 10.0):
    """Per-class weights: ``balanced`` = n / (k * n_c), ``sqrt`` = its square root, ``none``."""
    if mode == "none":
        return None
    counts = np.bincount(label_ids, minlength=n_labels).astype(float)
    counts[counts == 0] = 1.0
    w = len(label_ids) / (n_labels * counts)
    if mode == "sqrt":
        w = np.sqrt(w)
    w = np.clip(w, None, max_weight)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Temperature T minimizing val NLL of softmax(logits / T) (grid search)."""
    if len(labels) == 0:
        return 1.0
    best_t, best_nll = 1.0, float("inf")
    for t in np.arange(0.5, 5.01, 0.05):
        z = logits / t
        z = z - z.max(axis=1, keepdims=True)
        log_probs = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        nll = -log_probs[np.arange(len(labels)), labels].mean()
        if nll < best_nll:
            best_t, best_nll = float(t), float(nll)
    return round(best_t, 2)


def _training_args(**kwargs: Any) -> TrainingArguments:
    """TrainingArguments compatible with old (evaluation_strategy) and new (eval_strategy) versions."""
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" not in params and "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    return TrainingArguments(**kwargs)


def fit_transformer(cfg: dict[str, Any], data: dict[str, tuple], output_dir: Path) -> dict[str, Any]:
    """Fine-tune ``cfg["model_name"]`` and save the best model to ``output_dir``.

    ``data`` maps split -> (records, input_texts, labels) from ``data.prepare``.
    Returns training info: labels, best val macro-F1, temperature, log history.
    """
    seed = int(cfg.get("seed", 42))
    hf_set_seed(seed)

    _, x_train, y_train = data["train"]
    _, x_val, y_val = data["val"]
    labels = sorted(set(y_train))
    label2id = {lab: i for i, lab in enumerate(labels)}
    id2label = {i: lab for lab, i in label2id.items()}

    # Val examples whose label never occurs in train cannot be scored by the
    # Trainer; they are skipped here (but still counted in the final report).
    val_pairs = [(x, label2id[y]) for x, y in zip(x_val, y_val) if y in label2id]

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    tokenizer.truncation_side = "left"
    max_length = int(cfg.get("max_length", 256))

    def encode(texts: list[str], ids: list[int]) -> EncodedDataset:
        enc = tokenizer(texts, truncation=True, max_length=max_length)
        return EncodedDataset(dict(enc), ids)

    train_ds = encode(x_train, [label2id[y] for y in y_train])
    val_ds = encode([x for x, _ in val_pairs], [i for _, i in val_pairs])

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"], num_labels=len(labels), id2label=id2label, label2id=label2id
    )

    def compute_metrics(eval_pred) -> dict[str, float]:
        logits, gold = eval_pred
        preds = np.asarray(logits).argmax(axis=-1)
        return {
            "macro_f1": float(f1_score(gold, preds, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(gold, preds)),
        }

    batch_size = int(cfg.get("batch_size", 16))
    epochs = float(cfg.get("epochs", 5))
    steps_per_epoch = max(1, int(np.ceil(len(train_ds) / batch_size)))
    warmup_steps = int(float(cfg.get("warmup_ratio", 0.1)) * steps_per_epoch * epochs)
    ckpt_dir = output_dir / "checkpoints"

    args = _training_args(
        output_dir=str(ckpt_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=float(cfg.get("lr", 2e-5)),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        num_train_epochs=epochs,
        weight_decay=float(cfg.get("weight_decay", 0.01)),
        warmup_steps=warmup_steps,
        fp16=bool(cfg.get("fp16", True)) and torch.cuda.is_available(),
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=50,
        report_to="none",
        seed=seed,
    )
    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=int(cfg.get("early_stopping_patience", 2)))],
        class_weights=class_weights(
            train_ds.labels,
            len(labels),
            mode=cfg.get("class_weighting", "balanced"),
            max_weight=float(cfg.get("max_class_weight", 10.0)),
        ),
    )
    trainer.train()

    # Calibrate confidences on val (temperature scaling does not change argmax).
    val_out = trainer.predict(val_ds)
    temperature = fit_temperature(np.asarray(val_out.predictions, dtype=float), np.asarray(val_ds.labels))

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    if not cfg.get("keep_checkpoints", False):
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    return {
        "labels": labels,
        "best_val_macro_f1": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "epochs_trained": trainer.state.epoch,
        "temperature": temperature,
        "log_history": trainer.state.log_history,
    }
