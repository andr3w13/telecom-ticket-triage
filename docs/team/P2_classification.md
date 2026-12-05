# P2 — ML Engineer, классификация

Зона: `src/triage/classification/`, `configs/models/{intent,sub_intent}_*.yaml`, `configs/models/classification.yaml`,
`notebooks/10_p2_intent_training.ipynb`.
Подробности: [handoff/P2_classification.md](../handoff/P2_classification.md).

## Что уже есть

- `build_input`: единый формат входа модели, текущая реплика плюс до 3 реплик контекста с маркером `[MSG]`.
  Его же используют P3 и P4.
- **Baseline**: TF-IDF (слова и символы) + LogReg / LinearSVC, `class_weight=balanced`, параметр `C` подбирается по val.
- **Transformer-тренер** на HF Trainer:
  - модель `roberta-base`;
  - взвешенный loss, early stopping по val macro-F1;
  - temperature scaling для калибровки уверенности.

  Тренер универсальный, P3 обучает на нём sentiment и urgency.
- **Sub-intent**: одна плоская модель `intent/sub_intent`. На инференсе выбор идёт только среди sub-intent
  предсказанного intent.
- **Анализ**: confusion matrix, top-ошибки в CSV, отчёт по классам, ECE, latency p50/p95, иерархическая оценка.
- `ClassificationModule` уже подключён в `pipeline.py`. Пока обученных весов нет, пайплайн использует ключевые слова.
- Код проверен только на маленькой фикстуре. **На реальных данных и на GPU ещё не запускался.**

## Что делать дальше

1. **Дождаться `train/val.jsonl` от P1.** Пока данных нет, можно прогнать ноутбук 10 с `USE_FIXTURE = True`.
   Это smoke-тест на 2–3 минуты: он проверит совместимость версий transformers в Colab.
2. Локально (CPU): `python -m triage.cli train-baseline`. Получатся `reports/metrics/{intent,sub_intent}_baseline*.json`.
3. Colab (T4): `notebooks/10_p2_intent_training.ipynb` → Run all, около 30–60 минут.
   - Обучает transformer для intent и sub-intent.
   - Абляции: с контекстом и без; DeBERTa, если `RUN_DEBERTA = True`.
   - Latency.

   Результат приходит в `reports_p2.zip`. Распаковать в корень репозитория, закоммитить `reports/`.
   Веса оставить на Drive.
4. Скопировать веса в локальный `models/` и проверить, что `demo` показывает настоящий intent.
   Пути к весам заданы в `configs/models/classification.yaml`.
5. Когда появится gold test: `python -m triage.cli error-analysis`. В `reports/errors/intent_transformer_errors.csv`
   разметить `error_category` минимум у 30 ошибок, по категориям:
   - шум метки;
   - пограничный класс;
   - нужен контекст;
   - несколько тем;
   - опечатки.
6. Если CPU-latency слишком большая, есть рычаги:
   - `max_length: 128`;
   - `distilroberta-base`;
   - int8-квантизация или ONNX.
7. Слайды: baseline против transformer, влияние контекста, confusion matrix, разбор ошибок.

## Цели

Intent macro-F1: baseline ≥ 0.70, transformer ≥ 0.85. Sub-intent ≥ 0.70.
p95 latency всего пайплайна без генерации < 300 ms на CPU.

## Зависимости

От P1: данные. P3 использует твой тренер, поэтому изменения API тренера согласовывай с ним.
