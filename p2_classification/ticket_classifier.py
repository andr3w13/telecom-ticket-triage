

from pathlib import Path
from typing import Any
import json

import joblib
import numpy as np
import torch

from scipy.special import softmax

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


def _normalize(text: str) -> str:
    return " ".join(str(text).split())


def _turn_field(turn: Any, field: str) -> str:

    if isinstance(turn, dict):
        value = turn.get(field, "")
    else:
        value = getattr(turn, field, "")

    return str(value or "")


def build_input(
    text: str,
    context: list | None,
    use_context: bool = True,
    max_context_turns: int = 3,
    max_turn_chars: int = 300
) -> str:

    message = _normalize(text)

    if not use_context:
        return message

    lines = []

    turns = list(context or [])

    if max_context_turns > 0:
        turns = turns[-max_context_turns:]
    else:
        turns = []

    for turn in turns:

        turn_text = _normalize(
            _turn_field(turn, "text")
        )

        if not turn_text:
            continue

        if (
            max_turn_chars
            and len(turn_text) > max_turn_chars
        ):
            turn_text = turn_text[-max_turn_chars:]

        speaker = (
            _normalize(
                _turn_field(turn, "speaker")
            ).lower()
            or "unknown"
        )

        lines.append(
            f"{speaker}: {turn_text}"
        )

    lines.append(f"[MSG] {message}")

    return "\n".join(lines)


class TicketClassifier:

    """
    Классификатор основных категорий и подкатегорий обращений
    в службу поддержки телекоммуникационной компании.

    Доступные режимы:
        main     - сначала категория, затем подкатегория этой категории
        quality  — RoBERTa с мягким иерархическим ограничением
        balanced — RoBERTa с определением категории снизу вверх
        fast     — TF-IDF + LinearSVC
    """

    SUPPORTED_MODES = {
        "main",
        "quality",
        "balanced",
        "fast"
    }

    def __init__(
        self,
        mode: str = "quality",
        base_dir: str | Path | None = None,
        device: str = "cpu"
    ):

        if mode not in self.SUPPORTED_MODES:

            raise ValueError(
                f"Неподдерживаемый режим: {mode}"
            )

        self.mode = mode

        self.base_dir = (

            Path(base_dir).resolve()

            if base_dir is not None

            else Path(__file__).resolve().parent

        )

        self.device = torch.device(device)

        self.config = json.loads(

            (
                self.base_dir
                / "final_architecture_config.json"
            ).read_text(encoding="utf-8")

        )

        self.models_dir = self.base_dir / "models"

        preprocessing = self.config["preprocessing"]

        self.max_length = int(
            preprocessing["max_length"]
        )

        self.max_context_turns = int(
            preprocessing["max_context_turns"]
        )

        self.max_turn_chars = int(
            preprocessing["max_turn_chars"]
        )

        self.use_context = bool(
            preprocessing["use_context"]
        )

        self.alpha = float(
            self.config["hierarchy"]["alpha"]
        )

        self.temperature = float(
            self.config["calibration"]["temperature"]
        )

        self.threshold = float(
            self.config["routing"]["confidence_threshold"]
        )

        if self.temperature <= 0:
            raise ValueError("Температура должна быть положительной")

        if not 0 <= self.threshold <= 1:
            raise ValueError("Некорректный порог уверенности")

        self.intent_model = None
        self.sub_model = None
        self.tokenizer = None

        self._load_models()


    def _read_labels(self, model_dir):

        meta_path = model_dir / "meta.json"

        metadata = json.loads(
            meta_path.read_text(encoding="utf-8")
        )

        labels = list(metadata["labels"])

        if len(labels) != len(set(labels)):
            raise ValueError("В метаданных обнаружены повторяющиеся метки классов")

        return labels


    def _load_models(self):

        if self.mode == "fast":

            self.intent_model = joblib.load(

                self.models_dir
                / "intent_baseline_svm"
                / "model.joblib"

            )

            self.sub_model = joblib.load(

                self.models_dir
                / "sub_intent_baseline_svm"
                / "model.joblib"

            )

            return

        sub_path = (
            self.models_dir
            / "sub_intent_transformer"
        )

        self.sub_labels = np.asarray(
            self._read_labels(sub_path)
        )

        self.tokenizer = AutoTokenizer.from_pretrained(

            str(sub_path),

            local_files_only=True

        )

        self.tokenizer.truncation_side = "left"

        self.sub_model = (

            AutoModelForSequenceClassification

            .from_pretrained(
                str(sub_path),
                local_files_only=True
            )

            .to(self.device)

        )

        self.sub_model.eval()

        assert self.sub_model.config.num_labels == len(
            self.sub_labels
        )

        if self.mode in {"main", "quality"}:

            intent_path = (
                self.models_dir
                / "intent_transformer"
            )

            self.intent_labels = self._read_labels(
                intent_path
            )

            self.intent_model = (

                AutoModelForSequenceClassification

                .from_pretrained(
                    str(intent_path),
                    local_files_only=True
                )

                .to(self.device)

            )

            self.intent_model.eval()

            assert (
                self.intent_model.config.num_labels
                == len(self.intent_labels)
            )

            intent_label2id = {

                label: idx

                for idx, label in enumerate(
                    self.intent_labels
                )

            }

            self.parent_ids = np.asarray([

                intent_label2id[
                    label.split("/", 1)[0]
                ]

                for label in self.sub_labels

            ])


    def _preprocess(self, records):

        texts = []

        for record in records:

            text = record.get("text")

            if not isinstance(text, str):

                raise TypeError(
                    "Поле text должно быть строкой"
                )

            if not text.strip():

                raise ValueError(
                    "Поле text не должно быть пустым"
                )

            context = record.get("context", None)

            if context is None:
                context = []

            if not isinstance(context, list):

                raise TypeError(
                    "Поле context должно быть списком"
                )

            texts.append(

                build_input(

                    text=text,

                    context=context,

                    use_context=self.use_context,

                    max_context_turns=(
                        self.max_context_turns
                    ),

                    max_turn_chars=(
                        self.max_turn_chars
                    )

                )

            )

        return texts


    def _tokenize(self, texts):

        inputs = self.tokenizer(

            texts,

            padding=True,

            truncation=True,

            max_length=self.max_length,

            pad_to_multiple_of=8,

            return_tensors="pt"

        )

        return {

            key: value.to(self.device)

            for key, value in inputs.items()

        }


    @torch.inference_mode()
    def _get_logits(self, model, inputs):

        outputs = model(**inputs)

        return (

            outputs.logits

            .float()

            .cpu()

            .numpy()

        )


    def _make_result(
        self,
        intent,
        sub_intent,
        confidence=None
    ):

        intent = str(intent)
        sub_intent = str(sub_intent)

        parent = sub_intent.split("/", 1)[0]

        consistent = intent == parent

        if confidence is not None:

            confidence = float(confidence)

            threshold_passed = (
                confidence >= self.threshold
                and consistent
            )

        else:

            threshold_passed = None

        # Это лишь рекомендация классификатора.
        # Окончательное решение о маршрутизации принимает
        # интегрированная система обработки обращений.

        routing_recommendation = (

            "auto_route_candidate"

            if threshold_passed is True

            else "human_review"

        )

        return {

            "intent": intent,

            "sub_intent": sub_intent,

            "confidence": confidence,

            "consistent": bool(consistent),

            "mode": self.mode,

            "calibrated": (
                self.mode == "quality"
            ),

            "threshold_passed": threshold_passed,

            "routing_recommendation":
                routing_recommendation

        }


    def predict_batch(
        self,
        records: list[dict],
        batch_size: int = 1
    ) -> list[dict]:

        if batch_size < 1:
            raise ValueError("Некорректный размер батча")

        if not records:
            return []

        results = []

        for start in range(
            0, len(records), batch_size
        ):

            batch = records[
                start:start + batch_size
            ]

            texts = self._preprocess(batch)

            if self.mode == "fast":

                intent_predictions = (
                    self.intent_model.predict(texts)
                )

                sub_predictions = (
                    self.sub_model.predict(texts)
                )

                for intent, sub in zip(
                    intent_predictions,
                    sub_predictions
                ):

                    results.append(
                        self._make_result(
                            intent, sub
                        )
                    )

                continue

            inputs = self._tokenize(texts)

            sub_logits = self._get_logits(
                self.sub_model,
                inputs
            )

            if self.mode == "balanced":

                sub_ids = sub_logits.argmax(
                    axis=1
                )

                for sub in self.sub_labels[sub_ids]:

                    results.append(

                        self._make_result(

                            sub.split("/", 1)[0],

                            sub

                        )

                    )

                continue

            intent_logits = self._get_logits(
                self.intent_model,
                inputs
            )

            if self.mode == "main":
                # Декодирование из main. Выбор подкатегории ограничен выбранной темой.
                intent_probs = softmax(intent_logits, axis=1)
                for probs, logits in zip(intent_probs, sub_logits):
                    parent = int(probs.argmax())
                    allowed = np.flatnonzero(self.parent_ids == parent)
                    local_probs = softmax(logits[allowed])
                    best = int(local_probs.argmax())
                    row = self._make_result(
                        self.intent_labels[parent],
                        self.sub_labels[allowed[best]],
                        confidence=float(probs[parent]),
                    )
                    row["sub_confidence"] = float(local_probs[best])
                    results.append(row)
                continue

            joint_scores = (

                sub_logits

                + self.alpha
                * intent_logits[:, self.parent_ids]

            )

            probabilities = softmax(

                joint_scores / self.temperature,

                axis=1

            )

            sub_ids = probabilities.argmax(
                axis=1
            )

            for row, sub_id in zip(
                probabilities, sub_ids
            ):

                sub = self.sub_labels[sub_id]

                results.append(

                    self._make_result(

                        sub.split("/", 1)[0],

                        sub,

                        confidence=row[sub_id]

                    )

                )

        return results


    def predict(
        self,
        text: str,
        context: list | None = None
    ) -> dict:

        return self.predict_batch(

            [
                {
                    "text": text,
                    "context": context or []
                }
            ],

            batch_size=1

        )[0]
