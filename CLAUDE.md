# CLAUDE.md — Intelligent Telecom Support Ticket Triage

Общий план проекта для команды (5 человек) и для AI-ассистентов, которые работают в этом репозитории.
Постановка задачи лежит в [task.md](task.md). Этот файл описывает **что мы делаем, кто за что отвечает, как устроен код и по каким правилам работаем**.
Если решение здесь расходится с тем, что вы собираетесь сделать, сначала обсудите это с тимлидом, потом обновите этот файл.

**Зафиксированные решения:**

- **Сроки:** контрольные точки CP0–CP4 пока без дат, тимлид назначит их позже.
- **LLM:** открытая модель с Hugging Face (без платных API). Конкретная модель выбирается на старте и указывается в `configs/llm.yaml`.
- **GPU:** Google Colab.

---

## 1. Цель и что сдаём

Система получает сообщение клиента (можно вместе с историей диалога) и возвращает:
1. **intent / sub-intent** — тему обращения;
2. **sentiment** и **urgency**;
3. **сущности** (услуга, устройство, период проблемы и т.д.);
4. **маршрут**: очередь, приоритет, SLA;
5. **релевантные статьи** из базы знаний (KB);
6. **черновик ответа агенту** со ссылками на статьи, проверкой groundedness и отказом, если инструкций в KB не нашлось.

Что сдаём (в Git-репозитории): код, README с описанием подхода, инструкции по воспроизведению, презентацию и видео на 5–7 минут.

### Метрики (обязательные)
| Компонент | Метрика | Цель (ориентир) |
|---|---|---|
| Intent (baseline / transformer) | macro-F1 | ≥ 0.70 / ≥ 0.85 |
| Sub-intent | macro-F1 | ≥ 0.70 |
| Sentiment, Urgency | macro-F1 | ≥ 0.75 |
| NER | entity-level F1 (strict, seqeval) | ≥ 0.75 |
| Retrieval | Recall@1/3/5, MRR@10 | Recall@5 ≥ 0.90 |
| Generation | groundedness rate, citation accuracy, refusal precision/recall | groundedness ≥ 0.90 |
| Скорость | p95 latency без генерации / с генерацией | < 300 ms / < 5 s |

Целевые значения — это гипотезы. Скорректируем их после того, как будет готов gold-набор (CP1).

---

## 2. Данные: ключевые факты и решения

**Датасет:** `talkmap/telecom-conversation-corpus` (HF, лицензия MIT).
- 200 000 синтетических диалогов, около 3.73 млн строк (одна строка — одна реплика), ~738 MB.
- Колонки: `conversation_id`, `speaker` (`agent` / `client`), `date_time`, `text`.
- **Разметки нет совсем.** Язык английский. Вымышленный оператор «Union Mobile».
- Текст шумный: опечатки, обрезанные реплики, противоречия у агентов. В тексте встречаются PIN-коды, имена и номера, в демо и логах их **маскируем**.

**Принятые решения:**
- **Единица классификации** — реплика клиента (`speaker == client`) плюс контекст из ≤ 3 предыдущих реплик. Так мы соответствуем требованию работать «в рамках идущего диалога». Неинформативные реплики (приветствия, «my PIN is 1234») при сэмплировании отфильтровываем. Небольшой класс `other` оставляем, чтобы модель умела говорить «не про проблему».
- **Объём:** 4 000–5 000 размеченных реплик из ~2 500 диалогов. Сэмплирование стратифицируем по предварительной (keyword/LLM) теме, чтобы редкие классы не потерялись.
- **Разметка в два слоя:**
  - **silver** — LLM-разметка по JSON-схеме и гайдлайнам (`docs/annotation_guidelines.md`), используется для train/val;
  - **gold** — ~600 реплик, вручную проверенных командой, используется **только для test**. Пересечение ~150 примеров размечают двое, по нему считаем Cohen's κ. Спорные случаи решает тимлид.
  - Отдельно считаем согласие LLM-разметки с gold. Это «потолок» и честная оговорка для защиты.
- **Сплит строго по `conversation_id`** (GroupShuffleSplit), иначе получим утечку между train и test. Seed = 42.
- **Таксономия** (`configs/taxonomy.yaml`): v0 — гипотеза ниже, v1 фиксируется после EDA на CP1 и дальше **не меняется** без общего решения.

| intent | примеры sub-intent |
|---|---|
| `network_coverage` | no_signal, weak_signal_area, outage |
| `call_quality` | dropped_calls, poor_audio, cannot_call |
| `mobile_data` | no_internet, slow_speed, apn_settings, data_limit |
| `messaging` | sms_not_sent, sms_not_received, mms |
| `billing` | unexpected_charge, bill_explanation, refund |
| `payment` | payment_failed, autopay, top_up |
| `plan_change` | upgrade, downgrade, add_on, plan_info |
| `roaming` | activate_roaming, roaming_not_working, roaming_charges |
| `sim_esim` | activation, replacement, puk_locked, esim_transfer |
| `account` | personal_data, access_pin, ownership, cancellation |
| `device_support` | settings, voicemail, hotspot, new_device_setup |
| `number_porting` | port_in, port_out |
| `lost_stolen` | block_sim, device_blocking |
| `other` | greeting, thanks, off_topic |

- **Сущности (NER, BIO):** `SERVICE`, `DEVICE`, `TIME_PERIOD`, `LOCATION`, `AMOUNT`, `NETWORK_TECH` (3G/4G/5G/LTE/Wi-Fi calling), `PLAN`.
- **Urgency:** `low` (вопрос или информация), `medium` (неудобство, есть обходной путь), `high` (услуга не работает, денежный спор), `critical` (полная потеря связи, кража или мошенничество, повторное обращение с негативом). Точные правила описаны в гайдлайнах.
- **Sentiment:** `negative` / `neutral` / `positive`.

---

## 3. Роли

| # | Роль | Зона ответственности | Ключевые артефакты |
|---|---|---|---|
| **P1** | **Тимлид + Data Lead** | Таксономия, сэмплинг, LLM-разметка, gold-набор, EDA, сплиты. Плюс репозиторий, воспроизводимость, интеграция, README, сборка презентации и видео, приоритеты и снятие блокеров | `src/triage/data/`, `src/triage/labeling/`, `docs/annotation_guidelines.md`, `notebooks/01_eda.ipynb`, `README.md` |
| **P2** | **ML Engineer — Classification** | Общий training-фреймворк. Baseline (TF-IDF + LogReg/LinearSVC) и transformer (DeBERTa-v3 / RoBERTa) для intent и sub-intent. Анализ ошибок, калибровка уверенности, latency | `src/triage/classification/`, `reports/metrics/intent*.json` |
| **P3** | **NLP Engineer — NER + Sentiment/Urgency** | NER: rule-baseline (regex + gazetteer) и token-classification модель (опционально сравнение с GLiNER zero-shot). Sentiment и urgency на фреймворке P2. Правила маршрутизации `configs/routing.yaml` | `src/triage/ner/`, `src/triage/attributes/`, `src/triage/routing.py` |
| **P4** | **Search Engineer — KB + Retrieval** | Синтетическая KB (80–120 статей по таксономии, вычитанных вручную). Eval-набор запрос → статьи. BM25, dense (bge/e5), hybrid (RRF), фильтр по предсказанному intent, cross-encoder reranker. Recall@k и MRR | `kb/`, `src/triage/retrieval/`, `reports/metrics/retrieval.json` |
| **P5** | **LLM / Backend Engineer — Generation + Demo** | `LLMClient` (провайдер в конфиге, кеш ответов), генерация драфта с цитатами, проверка groundedness (NLI по предложениям и/или LLM-judge), логика отказа. FastAPI `/triage` и Streamlit/Gradio UI | `src/triage/generation/`, `src/triage/api/`, `app/`, `reports/metrics/generation.json` |

**Общие обязанности:**
- **Каждый** размечает ~120 gold-примеров на этапе 1 (около 1,5–2 часов).
- **Каждый** пишет 1–2 слайда о своём модуле (результаты, решения, ошибки) и записывает свою часть видео.
- **Каждый** должен уметь объяснить весь пайплайн целиком: перед защитой проводим кросс-ревью «расскажи модуль соседа».
- Code review: любой PR смотрит хотя бы один человек, который не автор. Пары ревьюеров: P2↔P3, P4↔P5, P1 смотрит интеграционные PR.

---

## 4. План работы

Главный принцип: **сначала сквозной пайплайн на заглушках, потом качество.** Интеграция не должна случиться в последний день.

### Этап 0 — Kickoff (первые 2–3 часа) → **CP0**
- P1: репозиторий, структура папок, `pyproject.toml`/`requirements.txt` с зафиксированными версиями, `.gitignore`, CLI-скелет, этот файл.
- Все вместе: утверждаем таксономию v0, схемы данных (раздел 6), выбираем конкретную открытую LLM с HF.
- P5: заглушки всех модулей с правильными интерфейсами. `pipeline.py` возвращает фиктивный `TriageResult`, UI его показывает.
- **CP0 = `python -m triage.cli demo` запускается и показывает mock-ответ.**

### Этап 1 — Данные (критический путь) → **CP1**
- P1: загрузка parquet, EDA (длины, число реплик, частые n-граммы, ручной просмотр ~300 диалогов), таксономия v1, фильтр информативных реплик, стратифицированный сэмпл, LLM-разметка silver (с кешем), подготовка gold-пакетов, κ, сплиты.
- P2 (параллельно, не дожидаясь разметки): training-фреймворк (конфиги, seed, логирование метрик), baseline на keyword-псевдометках, чтобы отладить код.
- P3: гайдлайны NER/urgency (вместе с P1), regex/gazetteer baseline, формат BIO-конвертации.
- P4: KB v0 (≥ 60 статей) по таксономии. В качестве материала берём реальные советы агентов из корпуса. Схема статьи, BM25-baseline.
- P5: `LLMClient`, промпт генерации v0, FastAPI и UI на заглушках.
- Все: ручная разметка gold.
- **CP1 = зафиксированы `data/processed/{train,val,test}.jsonl`, taxonomy v1, κ посчитан, KB v0 готова.**

### Этап 2 — Модели → **CP2**
- P2: baseline и transformer для intent и sub-intent на реальных данных, macro-F1 на gold test.
- P3: NER-модель, sentiment и urgency, routing-таблица.
- P4: eval-набор для retrieval (gold-запросы → релевантные `kb_id`, разметка через sub-intent и ручную проверку). Сравнение BM25 / dense / hybrid / +intent filter / +reranker.
- P5: генерация на реальных статьях, groundedness-checker, набор «неотвечаемых» запросов (~50, без статьи в KB) для оценки отказа.
- P1: интеграция реальных моделей в `pipeline.py`, сквозной прогон на test.
- **CP2 = демо работает на реальных моделях end-to-end, все метрики пишутся в `reports/metrics/`.**

### Этап 3 — Качество и анализ → **CP3**
- P2/P3: error analysis (confusion matrix, разбор 30+ ошибок по категориям), абляции (контекст или без, размер модели), latency, при необходимости дистилляция или ONNX.
- P4: подбор k, порога для отказа, гибридных весов. Влияние ошибок классификатора на retrieval.
- P5: тюнинг промпта и порогов отказа, примеры хороших и плохих драфтов для презентации.
- P1: сводная таблица результатов, раздел ограничений, проверка воспроизводимости.
- **CP3 = feature freeze. После него только багфиксы и материалы.**

### Этап 4 — Материалы и защита → **CP4**
- P1: README (подход, результаты, запуск), сборка презентации, сценарий видео.
- Чистый прогон «с нуля» по README на чужой машине (делает не автор кода).
- Видео 5–7 минут: P1 — задача и данные, P2 — классификация, P3 — NER/urgency/маршрутизация, P4 — retrieval, P5 — генерация и live-демо.
- Запасной план для демо: заранее записанный скринкаст и кеш LLM-ответов на offline-случай.
- Репетиция защиты с вопросами «от комиссии» (почему такая разметка, откуда уверенность в gold, где модель ошибается, что будет на реальных данных).
- **CP4 = ссылка на репозиторий загружена на платформу.**

### Соответствие критериям оценки
| Критерий (баллы) | Чем закрываем | Ответственный |
|---|---|---|
| Технический результат (40) | Все 5 компонентов, метрики на gold test | P2–P5 |
| Качество и воспроизводимость (20) | Pinned-версии, seed, конфиги, CLI/Makefile, обработка ошибок, тесты | P1 + все |
| Анализ и обоснование (15) | EDA, κ, baseline vs transformer, абляции, error analysis, ограничения | P1, P2, P3 |
| Демонстрация (10) | UI: сообщение → класс, маршрут, статьи, драфт | P5 |
| Оформление (5) | README, презентация | P1 |
| Онлайн-защита (10) | Кросс-ревью, репетиция | Все |

---

## 5. Архитектура и структура репозитория

```
message (+context)
   ├─► classification  → intent, sub_intent (+confidence)
   ├─► attributes      → sentiment, urgency
   ├─► ner             → entities
   ├─► routing         → queue, priority, SLA        (configs/routing.yaml)
   ├─► retrieval       → top-k KB articles           (query + intent filter)
   └─► generation      → draft + citations + groundedness check / refusal
```

```
.
├── CLAUDE.md, README.md, task.md
├── pyproject.toml / requirements.txt   # зафиксированные версии
├── Makefile                            # тонкая обёртка над CLI
├── configs/                            # data.yaml, taxonomy.yaml, routing.yaml, llm.yaml, models/*.yaml
├── data/                               # raw/ interim/ (в .gitignore); processed/*.jsonl — коммитим (они небольшие)
├── kb/                                 # kb.jsonl или articles/*.md
├── docs/                               # annotation_guidelines.md, presentation/
├── src/triage/
│   ├── data/          # загрузка, фильтрация, сэмплинг, сплиты
│   ├── labeling/      # LLM-разметка silver, экспорт/импорт gold
│   ├── classification/
│   ├── attributes/    # sentiment, urgency
│   ├── ner/
│   ├── retrieval/
│   ├── generation/    # LLMClient, draft, groundedness, refusal
│   ├── routing.py
│   ├── pipeline.py    # сборка TriageResult
│   ├── api/           # FastAPI
│   └── cli.py         # единая точка входа
├── app/               # Streamlit/Gradio UI
├── notebooks/         # NN_<owner>_<topic>.ipynb — только анализ, код из них не импортируется
├── reports/           # metrics/*.json, figures/
└── tests/
```

---

## 6. Контракты (менять только с согласия всех)

**Размеченный пример** (`data/processed/*.jsonl`):
```json
{
  "id": "<conversation_id>_<turn_idx>",
  "conversation_id": "98a6dbc9...",
  "turn_idx": 5,
  "context": [{"speaker": "agent", "text": "..."}],
  "text": "my internet has been super slow since monday on my iphone 13",
  "intent": "mobile_data",
  "sub_intent": "slow_speed",
  "sentiment": "negative",
  "urgency": "high",
  "entities": [{"start": 3, "end": 11, "label": "SERVICE", "text": "internet"}],
  "label_source": "llm | human",
  "split": "train | val | test"
}
```

**Статья KB** (`kb/kb.jsonl`): `kb_id` (`KB-001`), `title`, `intent`, `sub_intents[]`, `symptoms[]`, `steps[]`, `preconditions`, `escalation`, `source: "synthetic"`.

**Интерфейс модулей:** у каждого компонента есть класс с методами `load(config)` и `predict(text: str, context: list[dict] | None) -> dict`.

**Выход пайплайна** (`TriageResult`, Pydantic):
```json
{
  "intent": {"label": "mobile_data", "confidence": 0.93},
  "sub_intent": {"label": "slow_speed", "confidence": 0.81},
  "sentiment": {"label": "negative", "confidence": 0.88},
  "urgency": {"label": "high", "confidence": 0.74},
  "entities": [{"label": "DEVICE", "text": "iphone 13", "start": 0, "end": 0}],
  "route": {"queue": "L1_data", "priority": "P2", "sla_minutes": 60},
  "articles": [{"kb_id": "KB-014", "title": "...", "score": 0.82}],
  "draft": {"text": "... [KB-014]", "citations": ["KB-014"], "grounded": true,
            "unsupported_sentences": [], "refused": false, "refusal_reason": null},
  "latency_ms": {"classification": 25, "retrieval": 40, "generation": 1800}
}
```

**Отказ:** если лучший retrieval-score ниже порога, или в драфте есть предложения без подтверждения в статьях, или intent = `other` с низкой уверенностью, то драфт не выдаём. Возвращаем `refused: true` и рекомендацию эскалировать на L2.

---

## 7. Правила работы

- **Python 3.11.** Все зависимости с точными версиями. Новая зависимость добавляется только через PR.
- **Воспроизводимость:** `set_seed(42)` (random, numpy, torch, transformers) в каждом скрипте обучения. Пути и гиперпараметры берутся из `configs/`, в коде их нет. Каждый эксперимент пишет `reports/metrics/<task>_<model>.json` с конфигом, seed, git-хешем и метриками.
- **Запуск** через единый CLI: `python -m triage.cli <command>`. Makefile его дублирует для Linux/macOS (у части команды Windows, поэтому CLI основной).
  Планируемые команды: `setup`, `data`, `label`, `split`, `train-baseline`, `train-intent`, `train-attributes`, `train-ner`, `build-kb`, `eval-retrieval`, `eval-generation`, `eval-all`, `demo`.
- **Обучение** и LLM-разметка идут в Google Colab (T4) и должны там укладываться. **Инференс классификаторов в демо** должен работать на CPU.
- **LLM:** открытая модель с Hugging Face, вызывается только через `LLMClient`. Модель задаётся в `configs/llm.yaml`. Выбираем модель, которая помещается в T4 (при необходимости в 4-bit). Все ответы кешируются в `data/cache/` (так быстрее и повторяемо). Токен HF храним в `.env`, он в `.gitignore`, не коммитим.
- **Тестовый gold-набор не трогаем:** на нём не подбираем гиперпараметры (для этого есть val) и не добавляем его в промпты и few-shot.
- **В git не кладём:** сырые данные, веса моделей (они идут в HF Hub / Google Drive, ссылка в README), `.env`.
- **PII:** PIN, номера телефонов и карт маскируем при препроцессинге (`<PIN>`, `<PHONE>`).
- **Git:** ветки `feat/<area>-<short-desc>`, `fix/...`. В `main` попадаем только через PR с одним ревью. `main` всегда должен запускаться.
- **Обработка ошибок:** API не падает на пустом, очень длинном или неанглийском вводе, а возвращает понятную ошибку. Если LLM недоступна, демо показывает классификацию и статьи без драфта.
- **Язык:** README, отчёты и презентация на русском. Код, идентификаторы и docstrings на английском.
- **Синки:** короткий стендап утром и вечером (что сделал, что дальше, где блокер). На каждом CP — демо текущего состояния.

## 8. Риски и что с ними делаем
| Риск | Митигирующее действие |
|---|---|
| Нет разметки, LLM-метки шумные | Gold-набор, проверенный людьми, κ, согласие LLM с gold, честно описываем в ограничениях |
| Дисбаланс классов | Стратифицированный сэмплинг, class weights, macro-F1 |
| Утечка train/test | Сплит по `conversation_id` |
| Синтетический шумный текст, модель не обобщится | Отмечаем в ограничениях, проверяем на вручную написанных примерах |
| Медленная LLM-разметка в Colab, обрывы сессии | Кеш с дозаписью (resume), батчи, квантизация, сохранение промежуточных результатов на Google Drive |
| Поздняя интеграция | Контракты и заглушки с CP0, end-to-end на CP2 |
| Демо падает на защите | Offline-режим с кешем, записанный скринкаст |

## 9. Для AI-ассистентов (Claude Code и др.)
- Перед изменениями сверяйтесь с контрактами (раздел 6) и структурой (раздел 5). Не меняйте схемы данных и `TriageResult` по своей инициативе.
- Новый код кладите в соответствующий модуль `src/triage/<area>/`, не в ноутбуки.
- Не используйте test-сплит для подбора чего-либо. Не коммитьте данные, веса и `.env`.
- Если задача касается модуля другого участника, укажите это в описании PR.
