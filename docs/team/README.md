# Статус проекта и задачи команды

Здесь по одному файлу на участника: что уже лежит в репозитории и что делать дальше.
Подробные технические описания модулей лежат в [docs/handoff/](../handoff/).

| Роль | Файл | Подробности |
|---|---|---|
| P1 — тимлид + данные | [P1_data_lead.md](P1_data_lead.md) | [handoff/P1_data.md](../handoff/P1_data.md) |
| P2 — классификация intent / sub-intent | [P2_classification.md](P2_classification.md) | [handoff/P2_classification.md](../handoff/P2_classification.md) |
| P3 — NER, sentiment / urgency, маршрутизация | [P3_ner_attributes.md](P3_ner_attributes.md) | [handoff/P3_ner_attributes.md](../handoff/P3_ner_attributes.md) |
| P4 — база знаний и поиск | [P4_kb_retrieval.md](P4_kb_retrieval.md) | [handoff/P4_kb_retrieval.md](../handoff/P4_kb_retrieval.md) |
| P5 — генерация, API, демо | [P5_generation_demo.md](P5_generation_demo.md) | [handoff/P5_generation_demo.md](../handoff/P5_generation_demo.md) |

## Где мы сейчас

**CP0 пройден, к CP1 всё готово, кроме данных.** Весь код в `main`, 245 тестов проходят.
`python -m triage.cli demo` проводит сообщение через весь пайплайн. Модели пока заглушки:
- классификация работает на ключевых словах;
- NER, sentiment и urgency работают на правилах;
- поиск идёт по BM25;
- вместо LLM стоит экстрактивный mock.

Каждый модуль сам переходит на запасной вариант, если обученных весов нет. Поэтому демо не падает.

**Критический путь:** silver-разметка в Colab → сплиты → gold-разметка командой → обучение моделей.

**Обновление 08.12:** silver-разметка готова (Qwen2.5-7B, 4463 из 4500 реплик, 37 невалидных ответов).
- В репозитории лежат `data/processed/{silver_labeled,train,val}.jsonl`: train 3315 реплик, val 553.
  P2 и P3 могут обучать модели, test пока нет.
- Листы gold-разметки лежат в `data/annotation/batch_1..5.csv`, по 149 строк на человека.
  60 строк в каждом листе пустые, без подсказок LLM: это пересечение, по нему считаем κ.
- Первые бейзлайны на CPU (val, macro-F1):

| Модель | Метрика | Значение |
|---|---|---|
| intent TF-IDF с контекстом (по умолчанию) | macro-F1 | 0.69 |
| intent TF-IDF без контекста (абляция) | macro-F1 | 0.57 |
| sub-intent TF-IDF с контекстом | macro-F1 | 0.52 |
| sentiment TF-IDF | macro-F1 | 0.86 |
| urgency TF-IDF | macro-F1 | 0.60 |
| NER rules | entity F1 | 0.31 |

- Метрики сравниваются с silver-метками, а не с gold, поэтому это ориентир, а не итог.
- Известный шум silver:
  - сущности: SERVICE = `password`, NETWORK_TECH = `android 11`;
  - редкие sub-intent решены ревизией таксономии 1.1: классы с < 12 примерами слиты, теперь 47 sub-intent, минимум 13 примеров. Схема — `v1_merges` в `configs/taxonomy.yaml`.

## Порядок работ

```
P1: 01_p1_llm_labeling (Colab, 2.5–4 ч) ─► split ─► train/val ─► P2 (ноутбук 10), P3 (ноутбук 20)
                                        └► gold-export ─► разметка всеми (по 150 строк) ─► gold-import ─► split --final ─► честные метрики на test
P4: ноутбук 30 (сразу) ─► конфиг retrieval + порог ─► P5
P5: переразметка eval под реальную KB ─► ноутбук 40 ─► пороги отказа
```

## Общие правила (кратко)

- Python 3.11. Перед запуском: `pip install -r requirements.txt`. Код запускается так: `python -m triage.cli <команда>`.
  Все команды перечислены в `python -m triage.cli --help`.
- Тяжёлое (LLM, transformer) считаем только в Colab на T4. Локально запускаем только CPU-вещи: baseline, BM25, тесты.
- Ветка `feat/<область>-<описание>` → PR в `main` → ревью от одного человека, который не автор.
  Пары ревьюеров: P2↔P3, P4↔P5, интеграционные PR смотрит P1.
- **На test (gold) ничего не подбираем.** Пороги, гиперпараметры и few-shot берём только по val/dev.
- В git не кладём сырые данные, веса моделей и `.env`. Веса храним на Google Drive, ссылки идут в README.
- Метрики каждого эксперимента пишутся в `reports/metrics/*.json`. Их коммитим.
- Перед PR прогоняем тесты: `python -m pytest`.
- Контракты (формат данных, `TriageResult`, статья KB) меняем только после общего обсуждения.

## Задачи для всех

1. Gold-разметка: 150 строк на человека, примерно 2–2.5 часа. Листы раздаст P1, инструкция лежит в
   [annotation_guidelines.md](../annotation_guidelines.md), §6.
2. 1–2 слайда о своём модуле: результат, решения, ошибки. Плюс своя часть видео.
3. Уметь рассказать модуль соседа. Перед защитой будет кросс-ревью.
