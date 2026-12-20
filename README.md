# Intelligent Telecom Support Ticket Triage

Классификация обращений в телеком-поддержку (intent/sub-intent, sentiment, urgency), извлечение сущностей, маршрутизация, поиск инструкций в базе знаний и генерация черновика ответа.

> Черновик. План проекта и правила: [CLAUDE.md](CLAUDE.md). Постановка: [task.md](task.md).

## Быстрый старт

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m triage.cli demo
```

Демо UI: `streamlit run app/streamlit_app.py`. API: `uvicorn triage.api.main:app --reload`.

## Веса моделей

Веса не лежат в git. Без них демо работает на запасных вариантах (ключевые слова, правила, BM25).

**Классификация intent / sub-intent (P2).** RoBERTa-base и TF-IDF-бейзлайны: [p2_models_for_team.zip](https://drive.google.com/file/d/1Bw1QPVcLM8cCqfQ91tNhHFqbuw6Uocfx/view?usp=sharing) (1.1 ГБ).
SHA256: `1e28afc0d6cdb9e67a6a55d8c6b273cb9d32d3873668ca59ac8d731f61f9b502`.

```bash
unzip p2_models_for_team.zip -d /tmp/p2
mkdir -p models
cp -r /tmp/p2/p2_classification/models/intent_transformer /tmp/p2/p2_classification/models/sub_intent_transformer models/
```

**Sentiment / urgency (P3).** RoBERTa-base: [папка p3 на Drive](https://drive.google.com/drive/folders/1Pk-HNPrpwoOQmlEv2NuQFWTdJfypnuiK?usp=sharing), подпапки `models/sentiment_transformer` и `models/urgency_transformer` положить в `models/` репозитория. Без них (или без torch) используются TF-IDF-модели из `python -m triage.cli train-attributes`.

Пути `models/intent_transformer` и `models/sub_intent_transformer` указаны в `configs/models/classification.yaml`. Для RoBERTa нужен `torch` (CPU-сборки достаточно).

## Подход
TODO

## Результаты
TODO

## Воспроизведение
TODO
