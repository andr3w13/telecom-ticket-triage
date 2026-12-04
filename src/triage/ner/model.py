"""Inference backends that need heavy libraries (torch/transformers, gliner).

Imports are lazy (inside methods) so the rest of the package and the tests
work without torch installed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from triage.ner.bio import bio_to_spans, first_subword_predictions, tokenize_words
from triage.ner.data import resolve_path
from triage.schemas import Entity

META_FILE = "ner_meta.json"


def needs_prefix_space(model_name: str) -> bool:
    """Byte-level BPE tokenizers (RoBERTa, GPT-2, BART) need add_prefix_space
    to accept pre-split words."""
    name = model_name.lower()
    return any(k in name for k in ("roberta", "gpt2", "bart", "longformer"))


def pick_device(device: str = "auto") -> str:
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class TransformerNER:
    """Token-classification model fine-tuned by ``triage.ner.train.train_ner``.

    Text is split into words with the same tokenizer as in training
    (``tokenize_words``); the prediction of the first subword of each word
    becomes the word tag; tags are decoded back to char spans.
    """

    def __init__(self, model_dir: str | Path, device: str = "auto", max_length: int | None = None):
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.model_dir = resolve_path(model_dir)
        meta_path = self.model_dir / META_FILE
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.max_length = int(max_length or meta.get("max_length", 256))
        base_name = meta.get("model_name", str(self.model_dir))
        tok_kwargs = {"add_prefix_space": True} if needs_prefix_space(base_name) else {}
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, **tok_kwargs)
        self.model = AutoModelForTokenClassification.from_pretrained(self.model_dir)
        self.device = pick_device(device)
        self.model.to(self.device).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    def predict_batch(self, texts: list[str], batch_size: int = 32) -> list[list[Entity]]:
        import torch

        results: list[list[Entity]] = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            words_per_text = [tokenize_words(t) for t in chunk]
            # empty texts still need a placeholder word for the tokenizer
            batch_words = [[w.text for w in ws] or [""] for ws in words_per_text]
            enc = self.tokenizer(
                batch_words,
                is_split_into_words=True,
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits
            pred_ids = logits.argmax(-1).cpu().tolist()
            for b, (text, words) in enumerate(zip(chunk, words_per_text)):
                if not words:
                    results.append([])
                    continue
                word_preds = first_subword_predictions(enc.word_ids(b), pred_ids[b], len(words))
                tags = ["O" if p is None else self.id2label[p] for p in word_preds]
                results.append([Entity(**s) for s in bio_to_spans(text, words, tags)])
        return results

    def predict(self, text: str) -> list[Entity]:
        return self.predict_batch([text])[0]


class GlinerNER:
    """Zero-shot NER with GLiNER (https://github.com/urchade/GLiNER).

    ``labels`` maps our entity types to natural-language descriptions that
    GLiNER understands better than the raw codes.
    """

    def __init__(self, model_name: str, labels: dict[str, str], threshold: float = 0.5,
                 device: str = "auto"):
        from gliner import GLiNER

        self.model = GLiNER.from_pretrained(model_name)
        dev = pick_device(device)
        if dev != "cpu":
            self.model = self.model.to(dev)
        self.labels = labels
        self.reverse = {v: k for k, v in labels.items()}
        self.threshold = threshold

    def predict(self, text: str) -> list[Entity]:
        if not text.strip():
            return []
        raw: list[dict[str, Any]] = self.model.predict_entities(
            text, list(self.labels.values()), threshold=self.threshold
        )
        out = [
            Entity(label=self.reverse.get(r["label"], r["label"]), text=text[r["start"]:r["end"]],
                   start=int(r["start"]), end=int(r["end"]))
            for r in raw
        ]
        return sorted(out, key=lambda e: e.start)
