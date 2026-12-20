# Intelligent Telecom Support Ticket Triage

Система разбирает сообщение клиента телеком-оператора (можно вместе с историей диалога) и возвращает:

- тему обращения (intent и sub-intent);
- тональность и срочность;
- сущности: услуга, устройство, период, место, сумма, технология сети, тариф;
- маршрут: очередь, приоритет, SLA;
- подходящие статьи базы знаний;
- черновик ответа агенту со ссылками на статьи.

Черновик проверяется на опору на статьи (groundedness). Если в базе нет инструкции, система отказывается отвечать и советует эскалацию.

Данные: [talkmap/telecom-conversation-corpus](https://huggingface.co/datasets/talkmap/telecom-conversation-corpus) — 200 000 синтетических диалогов на английском, без разметки. Постановка задачи лежит в [task.md](task.md), план и правила работы команды — в [CLAUDE.md](CLAUDE.md).

## Результаты

Все цифры посчитаны на test из 595 реплик клиентов (595 разных диалогов) и взяты из `reports/metrics/`. Про то, как размечен test, читайте раздел «Данные и разметка» ниже: от этого зависит, как понимать цифры.

| Компонент | Метрика | Бейзлайн | Итоговая модель | Цель |
|---|---|---|---|---|
| Intent (16 классов) | macro-F1 | TF-IDF + LogReg: 0.62 | RoBERTa: **0.68** | 0.85 |
| Sub-intent (47 классов) | macro-F1 | TF-IDF + LogReg: 0.48 | RoBERTa: **0.52** | 0.70 |
| Sentiment | macro-F1 | TF-IDF: 0.82 | RoBERTa: **0.85** | 0.75 ✅ |
| Urgency | macro-F1 | TF-IDF: 0.43 | RoBERTa: **0.52** | 0.75 |
| NER | entity F1 (strict) | RoBERTa: 0.41 | правила: **0.64** | 0.75 |
| Retrieval | Recall@5 / MRR@10 (dev) | BM25: 0.96 / 0.85 | hybrid + intent: **1.00 / 0.95** | Recall@5 0.90 ✅ |
| Генерация | groundedness итоговых черновиков | — | **1.00** | 0.90 ✅ |
| Генерация | citation accuracy | — | **1.00** | — |
| Генерация | refusal precision / recall | — | **0.83 / 1.00** | — |
| Скорость | p95 без генерации, CPU | — | RoBERTa: **0.88 s** | 0.3 s |
| Скорость | p95 генерации, T4 | — | **6.9 s** | 5 s |

Пояснения к таблице:

- **Классификация.** На silver-val RoBERTa даёт 0.72 и 0.53, на test меньше. Чаще всего модель путает payment с billing, roaming с plan_change и mobile_data с digital_services (`reports/errors/`). Контекст из трёх предыдущих реплик заметно помогает: TF-IDF для intent без контекста даёт 0.57 на val, с контекстом 0.69.
- **Urgency.** Слабее всего распознаётся класс `critical`. В обучающей silver-разметке его меньше 1%, в test около 7%. Правила-сигналы (кража, мошенничество, повторное обращение) на test дали бы +0.04, но на val ухудшают результат на 0.04, поэтому в итоговой конфигурации они выключены (`reports/metrics/urgency_rules_ablation_val_test.csv`).
- **NER.** Правила обошли RoBERTa. Модель училась на сущностях из silver-разметки, а они шумные: строгий F1 между двумя LLM-разметчиками всего 0.39. Правила написаны по гайдлайнам, на которых построен test. Кроме того, правила работают за 1 ms, а RoBERTa на CPU за 620 ms.
- **Retrieval.** Оценка на dev-наборе P4: 397 запросов, из них 371 имеют ответ в базе. Intent от классификатора используется как мягкий буст, а не как фильтр. Мы проверили это так: заменили часть intent на случайные неверные. Жёсткий фильтр при 30% ошибок роняет Recall@5 BM25 до 0.72, а при 50% до 0.55. С бустом при тех же 50% ошибок Recall@5 остаётся 0.97, это не хуже поиска без intent.
- **Генерация.** Qwen2.5-7B-Instruct в 4-bit. До постобработки 73% ответов модели полностью подтверждены статьями. Неподтверждённые предложения вырезаются, поэтому итоговые черновики подтверждены на 100%. Генерацию оценивали на отдельной небольшой базе из 12 статей (см. «Ограничения»).
- **Скорость.** Обе цели по скорости не выполнены. На CPU четыре модели RoBERTa (intent, sub-intent, sentiment, urgency) дают p95 около 0.9 s. TF-IDF-модели работают за единицы миллисекунд, но теряют 3–9 пунктов F1. В демо оставили RoBERTa.

## Как это работает

```
сообщение (+ до 3 предыдущих реплик)
   │  маскирование PII (<PIN>, <PHONE>, <CARD> ...)
   ├─► classification  intent, sub-intent + confidence     RoBERTa-base, согласованное предсказание пары
   ├─► attributes      sentiment, urgency                  RoBERTa-base
   ├─► ner             сущности                            regex + газеттиры
   ├─► routing         очередь, приоритет, SLA              configs/routing.yaml
   ├─► retrieval       top-5 статей KB                     BM25 + bge-base (RRF), буст по intent
   └─► generation      черновик [KB-xxx] / отказ           Qwen2.5-7B-Instruct, проверка groundedness
```

Выход — объект `TriageResult` (Pydantic, `src/triage/schemas.py`). Каждый модуль загружается отдельно. Если весов или зависимостей нет, модуль переходит на запасной вариант и пишет причину в лог: classification на ключевые слова, attributes на TF-IDF, а затем на правила, retrieval без dense-модели на BM25. Если генерация недоступна, черновик помечается как отказ, а классификация и статьи всё равно возвращаются. Поэтому демо запускается на любой машине.

**Маршрутизация.** Intent определяет очередь: `L1_data`, `L1_billing`, `L2_security` и т.д. Urgency определяет приоритет и SLA: critical — P1, 15 мин; high — P2, 60 мин; medium — P3, 4 ч; low — P4, 24 ч. Кража, потеря и мошенничество сразу уходят во вторую линию.

**Отказ от черновика.** Черновик не выдаётся, если:

- статей нет;
- модель сама ответила, что в статьях нет ответа;
- больше трети утверждений не подтверждены статьями;
- intent равен `other` при низкой уверенности;
- LLM недоступна.

В этом случае в ответе `refused: true` и рекомендация эскалировать на L2.

## Данные и разметка

1. **Единица разметки.** Это реплика клиента плюс до трёх предыдущих реплик как контекст. Приветствия и реплики, где клиент только называет PIN, отфильтрованы. Из 200 000 диалогов стратифицированно по предварительной теме взято 4 500 реплик из 2 500 диалогов.
2. **Таксономия.** Её построили по EDA ([docs/eda.md](docs/eda.md)): 16 intent и 47 sub-intent, файл [configs/taxonomy.yaml](configs/taxonomy.yaml). По сравнению с исходным планом добавлены `equipment`, `digital_services` и `security_fraud`: классические темы покрывают только около 40% диалогов, а корпус включает ещё оборудование, страховку, VPN и т.п. Убран `number_porting`: в корпусе он не встретился. Sub-intent, у которых в silver меньше 12 примеров, слиты с соседними (57 → 47).
3. **Silver.** 4 463 реплики разметила Qwen2.5-7B-Instruct по JSON-схеме и [гайдлайнам](docs/annotation_guidelines.md), ещё 37 ответов оказались невалидными. Сплит сделан по `conversation_id`, seed 42: train 3 315 реплик (1 629 диалогов), val 553 (271 диалог).
4. **Test.** 595 реплик из отдельных диалогов, которые не пересекаются с train и val. План был такой: вся команда размечает test вручную и считает κ на пересечении. Мы успели проверить вручную только **50** строк. Остальные **545** вслепую, без подсказок Qwen, разметила вторая LLM — Claude Opus 5.5, строго по тем же гайдлайнам. Это записано в данных: `label_source = "human" | "llm"` и поле `annotator`. Сборка: `python -m triage.cli gold-assisted`.
5. **Согласие разметчиков** (`reports/metrics/labeling_agreement.json`). Каппу между людьми посчитать нельзя. Вместо неё:
   - **Qwen и Claude на 595 строках:** κ по intent 0.67, по sub-intent 0.55, по sentiment 0.73, по urgency 0.41. Strict F1 по сущностям 0.39.
   - **50 строк, проверенных человеком:** Qwen совпал с человеком по intent в 72% случаев, Claude в 54%. Но 31 из 50 строк человек правил, видя ответ Qwen. На 19 строках без подсказки совпадения почти равные: у Claude 10, у Qwen 11. Остальные расхождения в основном в спорных местах гайдлайнов, например завершающее «спасибо» в конце диалога.

Отсюда главный вывод для интерпретации результатов. Модели учились на разметке одной LLM, а проверяются на разметке, сделанной строже по гайдлайнам. Потолок качества задаёт согласие разметок, а не архитектура модели: Qwen и Claude сами совпадают по intent только на 70%.

## Быстрый старт (CPU)

Нужен Python 3.11 или новее.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-сборка, ~200 МБ вместо ~2.5 ГБ
pip install -r requirements.txt
pip install -e .
python -m triage.cli demo --text "my internet has been super slow since monday on my iphone 13"
```

Демо-интерфейс: `streamlit run app/streamlit_app.py`. API: `uvicorn triage.api.main:app --reload`, затем `POST /triage`. API не падает на пустом, слишком длинном или неанглийском вводе, а возвращает понятную ошибку.

Без весов (см. следующий раздел) всё тоже запускается, но на запасных вариантах. Черновик по умолчанию строит экстрактивный mock (`configs/llm.yaml → backend: mock`). Реальной LLM нужен GPU: `TRIAGE_LLM_BACKEND=transformers`. Чтобы показать демо без GPU, можно включить `TRIAGE_LLM_BACKEND=cache`: тогда ответы Qwen берутся из кеша `data/cache/llm/`. Сейчас кеш покрывает только eval-набор генерации и в git не входит (`data/cache/` в `.gitignore`).

## Веса моделей

Веса не хранятся в git. Их нужно разложить в `models/`.

**Intent и sub-intent.** RoBERTa-base и TF-IDF-бейзлайны лежат в архиве [p2_models_for_team.zip](https://drive.google.com/file/d/1Bw1QPVcLM8cCqfQ91tNhHFqbuw6Uocfx/view?usp=sharing) (1.1 ГБ). SHA256 архива: `1e28afc0d6cdb9e67a6a55d8c6b273cb9d32d3873668ca59ac8d731f61f9b502`.

```bash
unzip p2_models_for_team.zip -d /tmp/p2
mkdir -p models
cp -r /tmp/p2/p2_classification/models/intent_transformer /tmp/p2/p2_classification/models/sub_intent_transformer models/
```

**Sentiment и urgency.** RoBERTa-base лежит в [папке p3 на Drive](https://drive.google.com/drive/folders/1Pk-HNPrpwoOQmlEv2NuQFWTdJfypnuiK?usp=sharing). Подпапки `models/sentiment_transformer` и `models/urgency_transformer` положите в `models/` репозитория. Без них (или без torch) используются TF-IDF-модели, которые обучаются локально за секунды: `python -m triage.cli train-attributes`.

Пути к моделям задаются в `configs/models/classification.yaml` и `configs/models/attributes.yaml`. Модели retrieval (`BAAI/bge-base-en-v1.5`) и LLM скачиваются с Hugging Face автоматически. Токен HF (`HF_TOKEN` в `.env`, шаблон в `.env.example`) ускоряет загрузку.

## Воспроизведение

Всё запускается через единый CLI `python -m triage.cli <команда>`; полный список даёт `--help`. Для Linux и macOS те же команды есть в `Makefile`. Пути и гиперпараметры берутся из `configs/`, seed везде 42. Каждый эксперимент пишет `reports/metrics/<task>_<model>.json` с конфигом, seed и git-хешем.

**Локально, на CPU:**

```bash
python -m triage.cli data --download        # корпус с HF -> data/raw, parquet
python -m triage.cli eda                     # таблицы EDA -> reports/figures
python -m triage.cli sample                  # 4 500 реплик для разметки
# silver-разметка: Colab, notebooks/01_p1_llm_labeling.ipynb -> data/processed/silver_labeled.jsonl
python -m triage.cli split                   # train / val по conversation_id
python -m triage.cli gold-assisted --human-sheet data/annotation/human_batch_1_partial.csv --human-rows 50
python -m triage.cli split --final           # + test.jsonl
python -m triage.cli train-baseline          # TF-IDF intent / sub-intent
python -m triage.cli train-attributes        # TF-IDF sentiment / urgency
python -m triage.cli eval-ner --backend rules
python -m triage.cli build-kb                # kb/source/*.yaml -> kb/kb.jsonl
python -m triage.cli eval-retrieval
python -m triage.cli error-analysis --split test
python -m triage.cli eval-all                # сводная таблица reports/metrics
python -m pytest                             # тесты
```

Обработанные данные (`data/processed/*.jsonl`) и база знаний (`kb/`) лежат в репозитории, поэтому шаги до разметки можно пропустить.

**В Google Colab (T4).** Обучение и LLM выполняются в Colab-ноутбуках. Каждый ноутбук клонирует репозиторий и вызывает функции из `src/triage/`:

| Ноутбук | Что делает |
| --- | --- |
| `00_p1_eda` | EDA корпуса |
| `01_p1_llm_labeling` | silver-разметка Qwen2.5-7B (4-bit), кеш с продолжением на Drive |
| `10_p2_intent_training` | RoBERTa для intent и sub-intent |
| `20_p3_ner_attributes` | NER (RoBERTa), sentiment и urgency, абляция правил, latency |
| `30_p4_retrieval_eval` | BM25, dense, hybrid, reranker, буст по intent, порог отказа |
| `40_p5_generation_eval` | генерация, groundedness через NLI, отказы, latency |

## Структура репозитория

```
configs/            таксономия, маршрутизация, LLM, retrieval, модели
data/processed/     silver, train / val / test (jsonl)
data/annotation/    листы ручной разметки, разметка Claude
data/eval/          eval-наборы retrieval и генерации
kb/                 база знаний: 120 статей (kb/source/*.yaml -> kb/kb.jsonl)
src/triage/         код: data, labeling, classification, attributes, ner, retrieval, generation, routing, pipeline, api, cli
app/                Streamlit-демо, браузерный инструмент для gold-разметки (annotator.html)
notebooks/          EDA и Colab-ноутбуки
reports/            метрики, ошибки, графики
docs/               гайдлайны разметки, EDA, описания модулей (docs/handoff/)
tests/              pytest
```

## Ограничения

- **Синтетический корпус.** Диалоги сгенерированы, в них есть опечатки, обрывы и противоречия у агентов. Насколько модели перенесутся на реальные обращения, мы не проверяли.
- **Нет полностью ручного test.** 545 из 595 строк разметила LLM, хоть и вслепую и по гайдлайнам. Каппы между людьми нет. Метрики на test показывают согласие с одной строгой разметкой, это не истина в последней инстанции.
- **Обучение на LLM-разметке.** Шум silver ограничивает качество. Сильнее всего это видно на сущностях и на классе `critical` в urgency.
- **Генерация оценена изолированно.** Eval-набор генерации (90 запросов, из них в test 20 отвечаемых и 25 неотвечаемых) построен на отдельной базе из 12 статей со встроенным BM25. Сквозная оценка с реальной базой из 120 статей и retrieval P4 не проводилась. В такой постановке «неотвечаемых» вопросов, вероятно, меньше, и refusal recall может оказаться ниже.
- **База знаний синтетическая.** 120 статей написаны по таксономии и советам агентов из корпуса. Их вычитывал один человек.
- **Скорость.** На CPU пайплайн с четырьмя RoBERTa не укладывается в 300 ms, а генерация на T4 — в 5 s. Что можно сделать: дистилляция или ONNX для классификаторов, модель Qwen2.5-3B (профиль `fast` в `configs/llm.yaml`) или меньше `max_new_tokens` для LLM.

## Команда

| Роль | Зона |
|---|---|
| P1: тимлид, данные | таксономия, сэмплинг, LLM-разметка, test, сплиты, интеграция, README |
| P2: классификация | TF-IDF и RoBERTa для intent / sub-intent, иерархия, калибровка |
| P3: NER и атрибуты | NER, sentiment, urgency, правила, маршрутизация |
| P4: поиск | база знаний, BM25 / dense / hybrid / reranker, eval-набор retrieval |
| P5: генерация и демо | LLMClient, черновик и отказ, groundedness, API, Streamlit |
