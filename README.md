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

## Подход
TODO

## Результаты
TODO

## Воспроизведение
TODO
