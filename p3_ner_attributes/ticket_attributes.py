"""Определение сущностей, тональности, срочности и маршрута обращения."""

import json
import re
from pathlib import Path

if __package__:
    from .ner_rules import RuleNER
else:
    from ner_rules import RuleNER

import joblib
import torch
import yaml
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

BASE_DIR = Path(__file__).resolve().parent
WORD_PATTERN = re.compile(r"\d+(?:[.,:]\d+)+|\w+(?:-\w+)*|[^\w\s]")


def bio_to_spans(text, words, labels):
    """Восстанавливает интервалы и текст по предсказанным тегам."""
    spans = []
    current = None
    for word, tag in zip(words, labels, strict=True):
        if tag == "O":
            current = None
            continue
        prefix, kind = tag.split("-", 1)
        if prefix == "B" or current is None or current["label"] != kind:
            current = {"start": word.start(), "end": word.end(), "label": kind}
            spans.append(current)
        else:
            current["end"] = word.end()
    return [{**s, "text": text[s["start"]:s["end"]]} for s in spans]


def attribute_input(row, task, transformer=False):
    """Формирует вход с учётом задачи и модели."""
    text = row["text"]
    context = (row.get("context") or [])[-3:]
    if not transformer:
        if task == "sentiment" or not context:
            return text
        turns = [f"{t['speaker']}: {t['text']}" for t in context]
        return " | ".join(turns) + " [SEP] " + text

    text = " ".join(text.split())
    if task == "sentiment":
        return text
    lines = []
    for turn in context:
        message = " ".join(turn["text"].split())[-300:]
        if message:
            speaker = " ".join(turn["speaker"].split()).lower() or "unknown"
            lines.append(f"{speaker}: {message}")
    return "\n".join([*lines, f"[MSG] {text}"])


def read_meta(folder, name="meta.json"):
    """Читает параметры сохранённой модели."""
    path = folder / name
    if not path.is_file():
        raise FileNotFoundError("Не найдены метаданные модели P3. Проверьте наличие весов.")
    return json.loads(path.read_text(encoding="utf-8"))


def model_folder(base_dir, name):
    """Выбирает веса для разбиения main. Старые веса оставлены для сравнения."""
    folder = Path(base_dir) / "models"
    current = folder / "main" / name
    if current.is_dir():
        return current
    return folder / name


class NERTagger:
    """Извлечение сущностей по первым токенам слов."""

    def __init__(self, base_dir=BASE_DIR):
        folder = model_folder(base_dir, "ner/roberta-base")
        meta = read_meta(folder, "ner_meta.json")
        self.limit = meta["max_length"]
        self.tags = meta["labels"]
        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, use_fast=True, add_prefix_space=True, local_files_only=True,
        )
        self.model = AutoModelForTokenClassification.from_pretrained(
            folder, local_files_only=True,
        ).to("cpu").eval()

    @torch.inference_mode()
    def predict(self, text):
        """Возвращает тип, текст и символьные границы каждой сущности."""
        words = list(WORD_PATTERN.finditer(text))
        if not words:
            return []
        tokens = self.tokenizer(
            [word.group() for word in words], is_split_into_words=True,
            truncation=True, max_length=self.limit, return_tensors="pt",
        )
        word_ids = tokens.word_ids()
        pred = self.model(**tokens).logits[0].argmax(-1).tolist()
        tags = ["O"] * len(words)
        for i, word_id in enumerate(word_ids):
            if word_id is not None and (i == 0 or word_id != word_ids[i - 1]):
                tags[word_id] = self.tags[pred[i]]
        return bio_to_spans(text, words, tags)


class AttributeModel:
    """Один классификатор тональности или срочности."""

    def __init__(self, task, backend, base_dir=BASE_DIR):
        self.task = task
        self.backend = backend
        if backend == "tfidf":
            folder = model_folder(base_dir, f"attributes/{task}_tfidf_logreg")
            self.meta = read_meta(folder)
            self.model = joblib.load(folder / "model.joblib")
            self.labels = self.model.classes_.tolist()
        elif backend == "transformer":
            folder = model_folder(base_dir, f"{task}_transformer")
            self.meta = read_meta(folder)
            self.labels = self.meta["labels"]
            self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
            self.tokenizer.truncation_side = "left"
            self.model = AutoModelForSequenceClassification.from_pretrained(
                folder, local_files_only=True,
            ).to("cpu").eval()
        else:
            raise ValueError("Допустимые модели: tfidf и transformer.")

    @torch.inference_mode()
    def predict(self, text, context=None):
        """Возвращает метку и вероятность выбранного класса."""
        row = {"text": text, "context": context or []}
        message = attribute_input(row, self.task, self.backend == "transformer")
        if self.backend == "tfidf":
            probabilities = self.model.predict_proba([message])[0]
        else:
            tokens = self.tokenizer(
                message, truncation=True, max_length=self.meta["max_length"],
                return_tensors="pt",
            )
            logits = self.model(**tokens).logits[0].float()
            probabilities = torch.softmax(logits / self.meta["temperature"], dim=-1)
        idx = int(probabilities.argmax())
        return {"label": self.labels[idx], "confidence": float(probabilities[idx])}


class AttributesPredictor:
    """Настройка моделей тональности и срочности."""

    def __init__(self, sentiment="transformer", urgency="transformer", base_dir=BASE_DIR):
        self.sentiment = AttributeModel("sentiment", sentiment, base_dir)
        self.urgency = AttributeModel("urgency", urgency, base_dir)

    def predict(self, text, context=None):
        """Оценивает оба атрибута без повышения срочности по ключевым словам."""
        return {
            "sentiment": self.sentiment.predict(text, context),
            "urgency": self.urgency.predict(text, context),
        }


class Router:
    """Определение очереди, приоритета и срока реакции по правилам."""

    def __init__(self, base_dir=BASE_DIR):
        path = Path(base_dir) / "routing.yaml"
        self.config = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.levels = self.config["levels"]
        self.escalation = self.config["escalation"]

    def adjust_urgency(self, intent, urgency):
        """Учитывает минимальную срочность для темы обращения."""
        level = urgency if urgency in self.levels else "medium"
        floor = self.escalation["min_urgency_by_intent"].get(intent, level)
        return max(level, floor, key=self.levels.index)

    def route_with_reasons(self, intent, urgency, sentiment=None, sentiment_confidence=None):
        """Возвращает маршрут с объяснением применённых правил."""
        level = self.adjust_urgency(intent, urgency)
        queue = self.config["queues"].get(intent, self.config["default_queue"])
        reasons = [f"Для темы {intent} выбрана очередь {queue}."]
        if level != urgency:
            reasons.append(f"Срочность скорректирована с {urgency} до {level}.")
        if self.escalation["critical_to_l2"] and level == "critical" and queue.startswith("L1_"):
            queue = "L2_" + queue[3:]
            reasons.append("Критическое обращение передано на вторую линию.")

        priority_level = level
        bump = self.escalation["negative_bump"]
        if (
            bump["enabled"] and sentiment == "negative" and level in bump["urgencies"]
            and (sentiment_confidence is None or sentiment_confidence >= bump["min_confidence"])
        ):
            index = min(self.levels.index(level) + 1, len(self.levels) - 1)
            priority_level = self.levels[index]
            reasons.append("Отрицательная тональность повысила приоритет на одну ступень.")
        route = {"queue": queue, **self.config["priority"][priority_level]}
        reasons.append(f"Приоритет {route['priority']}, срок реакции {route['sla_minutes']} мин.")
        return route, reasons

    def route(self, intent, urgency, sentiment=None, sentiment_confidence=None):
        """Возвращает очередь, приоритет и SLA."""
        return self.route_with_reasons(intent, urgency, sentiment, sentiment_confidence)[0]


class TicketAttributes:
    """Объединение результата P2 с прогнозами P3 на CPU."""

    def __init__(self, base_dir=BASE_DIR):
        self.ner = RuleNER.from_yaml(Path(base_dir) / "ner_gazetteers.yaml")
        self.attributes = AttributesPredictor(base_dir=base_dir)
        self.router = Router(base_dir)

    def predict(self, text, classification, context=None):
        """Принимает исходное сообщение и словарь, полученный от TicketClassifier."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Для обработки нужна непустая реплика клиента.")
        intent = classification["intent"]
        sub = classification["sub_intent"]
        parent, separator, short = sub.partition("/")
        consistent = (not separator or parent == intent) and classification.get("consistent", True)
        attributes = self.attributes.predict(text, context)
        tone = attributes["sentiment"]
        raw = attributes["urgency"]["label"]
        route, reasons = self.router.route_with_reasons(
            intent, raw, tone["label"], tone["confidence"],
        )
        review = (
            not consistent
            or intent not in self.router.config["queues"]
            or classification.get("threshold_passed") is not True
            or classification.get("routing_recommendation") != "auto_route_candidate"
        )
        if review:
            reasons.append("Маршрут требует подтверждения оператором.")
        return {
            "intent": intent, "sub_intent": short if separator else sub,
            "classification": dict(classification), **attributes,
            "effective_urgency": self.router.adjust_urgency(intent, raw),
            "entities": self.ner.predict(text),
            "route": route, "reasons": reasons, "requires_review": review,
        }
