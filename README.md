# Intelligent Telecom Support Ticket Triage

Презентация: [открыть в браузере](https://andr3w13.github.io/telecom-ticket-triage/docs/presentation/slides.html) (исходник: [docs/presentation/slides.html](docs/presentation/slides.html)). Видео работы веб-приложения: [Яндекс Диск](https://disk.yandex.ru/i/pq1Okq_uLR5jDA).

Система разбирает сообщение клиента телеком-оператора (можно вместе с историей диалога) и возвращает:

- тему обращения (intent и sub-intent);
- тональность и срочность;
- сущности: услуга, устройство, период, место, сумма, технология сети, тариф;
- маршрут: очередь, приоритет, SLA;
- подходящие статьи базы знаний;
- черновик ответа агенту со ссылками на статьи.

Черновик проверяется на опору на статьи (groundedness). Если в базе нет инструкции, система отказывается отвечать и советует эскалацию.

Данные: [talkmap/telecom-conversation-corpus](https://huggingface.co/datasets/talkmap/telecom-conversation-corpus) — 200 000 синтетических диалогов на английском, без разметки. Подробно каждый модуль описан в [docs/modules/](docs/modules/), презентация лежит в [docs/presentation/](docs/presentation/).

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

На silver-val RoBERTa для intent и sub-intent даёт 0.72 и 0.53, на test меньше. Чаще всего модель путает payment с billing, roaming с plan_change и mobile_data с digital_services (разбор в `reports/errors/`). Контекст из трёх предыдущих реплик сильно помогает: TF-IDF для intent без контекста даёт 0.57 на val, с контекстом 0.69.

В urgency хуже всего распознаётся `critical`. В обучающей silver-разметке этого класса меньше 1%, в test около 7%. Мы пробовали правила-сигналы (кража, мошенничество, повторное обращение). На test они дали бы +0.04, но на val ухудшают результат на 0.04, так что в итоговой конфигурации их нет (`reports/metrics/urgency_rules_ablation_val_test.csv`).

В NER правила обошли RoBERTa. Модель училась на сущностях из silver-разметки, а они шумные: строгий F1 между двумя LLM-разметчиками всего 0.39. Правила же написаны прямо по гайдлайнам, по которым размечен test. И работают они за 1 ms, а RoBERTa на CPU за 620 ms.

Retrieval оценивали на отдельном dev-наборе: 397 запросов, у 371 из них есть ответ в базе. Intent от классификатора используется как мягкий буст, фильтром он не служит. Проверяли так: заменили часть intent на случайные неверные. Жёсткий фильтр при 30% ошибок роняет Recall@5 у BM25 до 0.72, при 50% до 0.55. С бустом при тех же 50% ошибок Recall@5 остаётся 0.97, это не хуже поиска без intent.

Черновики пишет Qwen2.5-7B-Instruct в 4-bit. До постобработки 73% ответов модели полностью подтверждены статьями. Неподтверждённые предложения вырезаются, поэтому итоговые черновики подтверждены на 100%. Генерацию оценивали на отдельной небольшой базе из 12 статей, подробнее в разделе «Ограничения».

Обе цели по скорости не выполнены. На CPU четыре модели RoBERTa (intent, sub-intent, sentiment, urgency) дают p95 около 0.9 s. TF-IDF-модели укладываются в единицы миллисекунд, но теряют 3–9 пунктов F1, поэтому в демо оставили RoBERTa.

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

Выход — объект `TriageResult` (Pydantic, `src/triage/schemas.py`). Каждый модуль загружается отдельно. Если весов или зависимостей нет, модуль переходит на запасной вариант и пишет причину в лог: classification на ключевые слова, attributes на TF-IDF, а затем на правила, retrieval без dense-модели на BM25. Если генерация недоступна, черновик помечается как отказ, а классификация и статьи всё равно возвращаются. Так что демо запускается на любой машине.

Очередь выбирается по intent: `L1_data`, `L1_billing`, `L2_security` и т.д. Приоритет и SLA зависят от urgency: critical — P1, 15 мин; high — P2, 60 мин; medium — P3, 4 ч; low — P4, 24 ч. Кража, потеря и мошенничество сразу уходят во вторую линию.

Черновик не выдаётся, если:

- статей нет;
- модель сама ответила, что в статьях нет ответа;
- больше трети утверждений не подтверждены статьями;
- intent равен `other` при низкой уверенности;
- LLM недоступна.

В этом случае в ответе `refused: true` и рекомендация эскалировать на L2.

## Данные и разметка

Размечаем реплику клиента вместе с тремя предыдущими репликами диалога. Приветствия и реплики, где клиент только называет PIN, отфильтрованы. Из 200 000 диалогов взят пул в 100 000, и из него стратифицированно по предварительной теме выбрано 4 500 реплик из 2 500 диалогов. Как это устроено, подробно описано в [docs/modules/data.md](docs/modules/data.md).

Таксономию построили по результатам EDA ([docs/eda.md](docs/eda.md)): 16 intent и 47 sub-intent, файл [configs/taxonomy.yaml](configs/taxonomy.yaml). По сравнению с первой версией добавились `equipment`, `digital_services` и `security_fraud`. Классические телеком-темы покрывают только около 40% диалогов, остальное — оборудование, страховка, VPN и т.п. `number_porting` убрали, в корпусе он не встретился. Sub-intent, у которых в silver меньше 12 примеров, слили с соседними (было 57, стало 47).

Silver: 4 463 реплики разметила Qwen2.5-7B-Instruct по JSON-схеме и [гайдлайнам](docs/annotation_guidelines.md), ещё 37 ответов оказались невалидными. Сплит по `conversation_id`, seed 42: train 3 315 реплик (1 629 диалогов), val 553 (271 диалог).

Test: 595 реплик из отдельных диалогов, которых нет ни в train, ни в val. Мы собирались разметить test вручную всей командой и посчитать κ между людьми, но успели проверить только 50 строк. Остальные 545 вслепую, не видя ответов Qwen, разметила вторая LLM, Claude Opus 5.5, по тем же гайдлайнам. Источник метки записан у каждой строки: `label_source = "human" | "llm"` и поле `annotator`. Собирается test командой `python -m triage.cli gold-assisted`.

Каппу между людьми посчитать нельзя, поэтому согласие оценили иначе (`reports/metrics/labeling_agreement.json`). Qwen и Claude на 595 строках: κ по intent 0.67, по sub-intent 0.55, по sentiment 0.73, по urgency 0.41, strict F1 по сущностям 0.39. На 50 строках, проверенных человеком, Qwen совпал с человеком по intent в 72% случаев, Claude в 54%. Но 31 из этих 50 строк человек правил, видя ответ Qwen. На 19 строках без подсказки результаты почти равные: 10 совпадений у Claude, 11 у Qwen. Остальные расхождения в основном приходятся на спорные места гайдлайнов, например на «спасибо» в конце диалога.

Отсюда главное, что нужно помнить, читая метрики. Модели учились на разметке одной LLM, а проверяются на более строгой разметке другой. Потолок качества здесь задаёт согласие разметок: Qwen и Claude сами совпадают по intent только примерно в 70% случаев.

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

### Веб-интерфейс

После установки из корня репозитория (с активированным `.venv`) выполните:

```bash
streamlit run app/streamlit_app.py
```

Интерфейс откроется в браузере на http://localhost:8501. Первый запуск занимает до минуты, пока загружаются модели. Дальше:

1. Выберите пример из списка «Пример для демо» или впишите своё сообщение на английском. Историю диалога можно добавить в соседнее поле, по одной реплике на строку: `agent: ...` или `client: ...`.
2. Нажмите «Обработать». Интерфейс покажет intent и sub-intent, тональность, срочность, маршрут, найденные сущности, статьи базы знаний и черновик ответа.
3. В боковой панели выбирается, кто пишет черновик: `mock` собирает его из шагов статьи без LLM и работает на любой машине, `cache` берёт готовые ответы Qwen из `data/cache/llm/`, `transformers` запускает Qwen по-настоящему и требует GPU.

Если порт 8501 занят, добавьте `--server.port 8502`.

### API

`uvicorn triage.api.main:app --reload`, затем `POST /triage`. API не падает на пустом, слишком длинном или неанглийском вводе, а возвращает понятную ошибку.

Без весов (см. следующий раздел) всё тоже запускается, но на запасных вариантах. Черновик по умолчанию строит экстрактивный mock (`configs/llm.yaml → backend: mock`). Реальной LLM нужен GPU: `TRIAGE_LLM_BACKEND=transformers`. Чтобы показать демо без GPU, можно включить `TRIAGE_LLM_BACKEND=cache`: тогда ответы Qwen берутся из кеша `data/cache/llm/`. Сейчас кеш покрывает eval-набор генерации и примеры для демо, в git он не входит (`data/cache/` в `.gitignore`).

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
data/annotation/    50 строк ручной разметки и разметка test от Claude
data/eval/          eval-наборы retrieval и генерации
kb/                 база знаний: 120 статей (kb/source/*.yaml -> kb/kb.jsonl)
src/triage/         код: data, labeling, classification, attributes, ner, retrieval, generation, routing, pipeline, api, cli
app/                Streamlit-демо
notebooks/          EDA и Colab-ноутбуки
reports/            метрики, ошибки, графики
docs/               гайдлайны разметки, EDA, описания модулей (docs/modules/), презентация (docs/presentation/)
tests/              pytest
```

## Ограничения

Корпус синтетический: в диалогах есть опечатки, обрывы и противоречия у агентов. Как модели поведут себя на настоящих обращениях, мы не проверяли.

Полностью ручного test нет. 545 из 595 строк разметила LLM, пусть вслепую и по гайдлайнам, а каппы между людьми нет. Метрики на test показывают согласие с одной строгой разметкой, и их стоит читать именно так.

Модели учились на LLM-разметке, и её шум ограничивает качество. Сильнее всего это видно на сущностях и на классе `critical` в urgency.

Генерацию оценивали отдельно от поиска. Eval-набор генерации (90 запросов, из них в test 20 отвечаемых и 25 неотвечаемых) построен на отдельной базе из 12 статей со встроенным BM25. Сквозной оценки с полной базой из 120 статей и основным retrieval не было. В такой постановке «неотвечаемых» вопросов, скорее всего, меньше, и refusal recall может оказаться ниже.

База знаний тоже синтетическая. 120 статей написаны по таксономии и советам агентов из корпуса, вычитывал их один человек.

По скорости не уложились: на CPU пайплайн с четырьмя RoBERTa не влезает в 300 ms, генерация на T4 не влезает в 5 s. Ускорить можно дистилляцией или ONNX для классификаторов, а для LLM взять Qwen2.5-3B (профиль `fast` в `configs/llm.yaml`) или уменьшить `max_new_tokens`.

## Команда

| Роль | Зона |
|---|---|
| P1: тимлид, данные | таксономия, сэмплинг, LLM-разметка, test, сплиты, интеграция, README |
| P2: классификация | TF-IDF и RoBERTa для intent / sub-intent, иерархия, калибровка |
| P3: NER и атрибуты | NER, sentiment, urgency, правила, маршрутизация |
| P4: поиск | база знаний, BM25 / dense / hybrid / reranker, eval-набор retrieval |
| P5: генерация и демо | LLMClient, черновик и отказ, groundedness, API, Streamlit |

## Использование нейросетей

Чтобы ускорить разработку, мы пользовались нейросетями Claude Code и GitHub Copilot: они помогали писать код, тесты и документацию. Отдельно, как часть метода, LLM использовались для разметки данных. Train и val разметила Qwen2.5-7B-Instruct, 545 строк test разметил Claude Opus 5.5 (см. «Данные и разметка»).
