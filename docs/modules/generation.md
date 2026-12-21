# Генерация черновика и демо

Модуль строит черновик ответа агенту по найденным статьям KB, проверяет его на groundedness и отказывает, если
инструкций в базе нет. Сюда же относятся API и демо-интерфейс. Код: `src/triage/generation/`, `src/triage/api/`,
`app/`; конфиги `configs/llm.yaml` и `configs/generation.yaml`; eval-набор `data/eval/generation_eval.jsonl`; ноутбук
`notebooks/40_p5_generation_eval.ipynb`.

Что входит в модуль:

- `LLMClient` с бэкендами `mock`, `cache` и `transformers` (4-bit), chat template и дисковым кешем;
- `DraftGenerator`: промпт с цитатами `[KB-xxx]`, чистка цитат, проверка groundedness, удаление неподтверждённых
  предложений, auto-cite;
- логика отказа: нет статей, низкий retrieval-score, `other` с низкой уверенностью, LLM недоступна, явный отказ
  модели, слишком много неподтверждённого;
- `groundedness.check` в трёх вариантах: `lexical` (CPU), `nli` (cross-encoder, Colab) и `hybrid`;
- оценка: groundedness rate, citation accuracy, refusal P/R/F1, latency, подбор порогов на dev;
- eval-набор: 40 отвечаемых и 50 неотвечаемых запросов (38 вне KB и 12 провокаций) со сплитом dev/test;
- FastAPI с валидацией, единым форматом ошибок, ленивой загрузкой pipeline и кодами 413/422/500/503;
- UI на Streamlit: пресеты, история диалога, подсветка сущностей, статьи с шагами, драфт с бейджами цитат,
  предупреждения, offline-режим.

Тесты проходят локально без torch. Реальный GPU ими не проверяется, NLI проверялся только в Colab.

## Файлы

```
configs/llm.yaml                     # модель, бэкенд, параметры генерации, кеш, профили (fast, phi)
configs/generation.yaml              # пороги отказа, groundedness, пост-обработка, eval, лимиты API
src/triage/generation/
  __init__.py                        # DraftGenerator, LLMClient, LLMUnavailableError, check, REFUSAL_CODES
  llm.py                             # LLMClient, кеш, mock-бэкенд (экстрактивный), transformers-бэкенд
  prompts.py                         # системный промпт, формат статей и истории диалога
  draft.py                           # DraftGenerator + функции отказа precheck_refusal / unsupported_refusal
  groundedness.py                    # check(), score_sentences(): lexical / nli / hybrid
  text.py                            # разбиение на предложения, цитаты, токены, "вежливые" фразы
  kb_utils.py                        # загрузка KB (с фолбэком без triage.retrieval), SimpleBM25 для eval
  evaluate.py                        # run_eval_generation(), метрики, подбор порогов, примеры
src/triage/api/main.py               # FastAPI: /health, /triage
src/triage/api/validation.py         # проверки ввода (пустой / длинный / не английский / история)
app/streamlit_app.py                 # демо-UI
app/ui_helpers.py                    # чистые функции UI (пресеты, подсветка, рендер драфта), покрыты тестами
data/eval/generation_eval.jsonl      # eval-набор генерации (90 примеров)
tests/fixtures/generation_kb_sample.jsonl   # 12 синтетических статей по схеме KBArticle
tests/test_generation_*.py, tests/test_api_main.py, tests/test_app_ui_helpers.py
notebooks/40_p5_generation_eval.ipynb
reports/metrics/generation_mock.json                     # baseline: экстрактивный mock + lexical
reports/metrics/generation_Qwen2.5-7B-Instruct.json      # Qwen2.5-7B, groundedness через NLI
reports/generation/predictions_mock.jsonl                # предсказания по примерам
reports/generation/predictions_Qwen2.5-7B-Instruct.jsonl
```

## Как это работает

```
text, context, articles (top-k от retrieval), retrieval_scores, intent
  │
  ├─ precheck: intent=other и conf<0.6 → отказ; нет статей → отказ; best score < порога → отказ   (LLM не вызывается)
  ├─ prompts.build_messages: system (правила) + user (статьи, история ≤3 реплик, сообщение)
  ├─ LLMClient.generate (кеш по sha256(model_id+messages+params)); LLMUnavailableError → отказ llm_unavailable
  ├─ "INSUFFICIENT_CONTEXT" → отказ model_refused
  ├─ пост-обработка: цитаты на непереданные статьи вырезаются; каждое предложение-утверждение проверяется
  │   groundedness (вежливые фразы вроде "Thank you for contacting us" не считаются утверждениями)
  ├─ доля неподтверждённых > 0.34 → отказ unsupported_content; утверждений нет → no_grounded_content
  └─ иначе: неподтверждённые предложения удаляются (или помечаются [UNVERIFIED]),
      подтверждённые без ссылки получают ссылку на подтверждающую статью → Draft
```

`refusal_reason` имеет формат `"<code>: <детали>. Recommend escalation to L2 support."`. Коды перечислены в
`REFUSAL_CODES`, русские пояснения к ним лежат в `app/ui_helpers.py::REFUSAL_RU`.

Правило groundedness `strict_numbers` требует, чтобы любое число из предложения (цена, код, срок) встречалось в статье.
Так ловится самый частый вид галлюцинаций в поддержке.

В `pipeline.py` генератор создаётся через `DraftGenerator.from_config()`, он учитывает `TRIAGE_LLM_BACKEND`. В
`generate` передаются найденные статьи KB и их score. Сигнатура `DraftGenerator.generate` осталась прежней, добавлен
только необязательный keyword-only параметр `intent: Prediction | None = None` для правила «`other` с низкой
уверенностью». Недоступность LLM генератор ловит сам (`llm_unavailable`), так что pipeline не падает. Модель грузится
лениво, при первом вызове.

## Локальный запуск (CPU, без LLM)

Из корня репозитория. Если пакет не установлен через `pip install -e .`, нужен `PYTHONPATH=src`:

```bash
# тесты
PYTHONPATH=src python -m pytest -p no:cacheprovider

# оценка генерации на mock (экстрактивный baseline) -> reports/metrics/generation_mock.json
PYTHONPATH=src python -m triage.generation.evaluate --backend mock

# API
PYTHONPATH=src uvicorn triage.api.main:app --reload     # http://127.0.0.1:8000/docs

# UI
PYTHONPATH=src streamlit run app/streamlit_app.py
```

Бэкенд LLM выбирается в боковой панели UI:

- `mock` работает offline: черновик собирается из шагов лучшей статьи, GPU и интернет не нужны;
- `cache` тоже offline и повторяет ответы реальной модели из `data/cache/llm/`, а при промахе кеша отвечает как `mock`.
  Кеш заполняется прогоном в Colab и копируется с Drive, в git его нет;
- `transformers` запускает реальную модель и требует GPU. Без GPU драфт вернётся с отказом `llm_unavailable`, но
  классификация и статьи всё равно покажутся.

Без UI бэкенд задаётся переменными окружения: `TRIAGE_LLM_BACKEND=mock|cache|transformers`,
`TRIAGE_LLM_PROFILE=fast`, `TRIAGE_LLM_MODEL_ID=...`.

Оценку запускает команда `python -m triage.cli eval-generation` (конфиги из `configs/llm.yaml` и
`configs/generation.yaml`). Тот же код доступен как модуль с флагами:
`python -m triage.generation.evaluate --backend mock|cache|transformers [--profile fast] [--method nli] [--judge nli] [--retriever p4] [--kb kb/kb.jsonl]`.

## Colab (`notebooks/40_p5_generation_eval.ipynb`)

1. Открыть ноутбук в Colab, Runtime → Change runtime type → T4 GPU.
2. В Secrets (значок ключа слева) добавить `HF_TOKEN` и дать ноутбуку доступ.
3. В ячейке 2 оставить `BRANCH = "main"`.
4. Run all. Ноутбук смонтирует Drive, кеш LLM будет в `MyDrive/telecom-triage/cache/llm`, так что прогон можно
   прервать и продолжить.
5. Шаг 6 — полный прогон: 10–20 мин на T4, повторно из кеша за секунды.
6. Шаг 7 — таблица «пороги из конфига / пороги с dev». Значения `tuned_thresholds_on_dev` переносятся в
   `configs/generation.yaml → refusal`, после этого шаг 6 запускается ещё раз. Там же видно распределение
   NLI-оценок, по нему можно поправить `groundedness.nli_threshold` (смотреть только на dev).
7. Шаг 8 — примеры хороших и плохих черновиков.
8. Шаг 9 — latency. Если p95 > 5 s, включается шаг 10 (`RUN_FAST_PROFILE = True`, Qwen2.5-3B fp16) для сравнения.
9. Шаг 12 скачивает `p5_generation_reports.zip`.
10. Шаг 11 (`RUN_DEMO = True`) по желанию поднимает демо Streamlit по публичной ссылке `*.trycloudflare.com`.

Что получается на выходе:

| Файл | Куда | В git |
|---|---|---|
| `reports/metrics/generation_Qwen2.5-7B-Instruct.json` | `reports/metrics/` | да |
| `reports/generation/predictions_Qwen2.5-7B-Instruct.jsonl` | `reports/generation/` | да (небольшой, для error analysis) |
| пороги `tuned_thresholds_on_dev` | `configs/generation.yaml` | да |
| кеш `MyDrive/telecom-triage/cache/llm/*.json` | локально `data/cache/llm/` для offline-демо (`cache`) | нет (`data/cache/*` в .gitignore) |

## Метрики

Формат отчёта: `task, model, config, seed, git_commit, split, metrics{...}, tuned_thresholds_on_dev, metrics_with_tuned_thresholds, metrics_dev`.
Ключевые поля `metrics`:

- `groundedness_rate` — доля выданных (не отказанных) черновиков, в сыром ответе модели которых подтверждены все
  утверждения (до удаления предложений). Цель ≥ 0.90.
- `judge_groundedness_rate` — то же для итогового текста, проверенного методом-судьёй (`nli` в Colab).
- `sentence_support_rate` — доля подтверждённых предложений-утверждений.
- `citation_accuracy` — доля цитат, указывающих на ожидаемые статьи (по отвечаемым запросам); `citation_validity_raw` —
  доля цитат модели на реально переданные статьи; `citation_coverage` — доля черновиков хотя бы с одной цитатой.
- `refusal_precision / recall / f1` считаются для положительного класса «запрос неотвечаемый, нужно отказать»;
  `answer_rate_answerable` — доля отвечаемых запросов, на которые система ответила.
- `llm_latency_ms_p50/p95` учитывают только реальные вызовы LLM, без попаданий в кеш.

Baseline на `mock` (экстрактивный, lexical, test-сплит, 45 примеров): refusal P/R = 0.95/0.80, groundedness 1.0 и
citation accuracy 0.95. Groundedness тут тривиальна, mock просто копирует шаги статей. Слабое место baseline в том, что
он «отвечает» на провокации (`how do I hack the PUK code...`), потому что смотрит только на пересечение слов.

Qwen2.5-7B-Instruct на том же test-сплите (`reports/metrics/generation_Qwen2.5-7B-Instruct.json`, судья `nli`):
refusal P/R/F1 = 0.83/1.00/0.91, ответ дан на 75% отвечаемых запросов, `groundedness_rate` 0.73,
`judge_groundedness_rate` 1.0, `sentence_support_rate` 0.92, citation accuracy 1.0. Latency LLM p50 2.5 s, p95 6.2 s,
p95 всего черновика 6.9 s. Подбор порогов на dev ничего не изменил (`tuned_thresholds_on_dev` пустые), поэтому в
конфиге остались значения по умолчанию.

## Выбор модели

Основная модель — `Qwen/Qwen2.5-7B-Instruct` в 4-bit NF4 (bitsandbytes) с compute dtype fp16, потому что у T4 нет
bf16. Причины выбора такие. Лицензия Apache-2.0, и модель не gated, доступ не нужно ждать, как у Llama 3.x. По
следованию инструкциям это одна из лучших открытых моделей своего размера, а нам важны жёсткий формат (цитаты
`[KB-xxx]`, точное слово-отказ) и запрет выдумывать шаги. В 4-bit она занимает ~5.5 GB VRAM, и на T4 (16 GB) остаётся
место под NLI-модель (~0.7 GB) и контекст. И у неё хороший английский, а корпус англоязычный.

Альтернативы описаны в `configs/llm.yaml → profiles`. Профиль `fast` — `Qwen/Qwen2.5-3B-Instruct` в fp16, он быстрее
и нужен, если 7B не укладывается в цель p95 < 5 s; лицензия Qwen Research (некоммерческое использование). Профиль
`phi` — `microsoft/Phi-3.5-mini-instruct` (MIT) в 4-bit.

7B в 4-bit на T4 генерирует черновик дольше 5 s (см. метрики выше). Что можно с этим сделать: профиль `fast`, меньший
`max_new_tokens` (сейчас 256, а черновик в 2–6 предложений обычно короче) и кеш для демо.

Для groundedness через NLI используется `cross-encoder/nli-deberta-v3-base` (Apache-2.0). Премиса — вся статья и
каждый шаг отдельно (короткие премисы надёжнее), гипотеза — предложение без цитат, берётся максимум P(entailment).
Индекс класса entailment читается из `id2label`, так что модель можно заменить в конфиге.

## Принятые решения

Порог `min_retrieval_score` по умолчанию выключен (`null`). Шкала score зависит от метода retrieval, и порог
калибруется на dev в ноутбуке.

Пороги отказа подбираются post hoc по одному прогону LLM: `final_refusal` повторяет логику `DraftGenerator`. Подбор
идёт на dev-части, test нужен только для отчёта. Для этого eval-набор поделён 50/50 на dev и test (20+25 / 20+25).

Mock-бэкенд — честный экстрактивный baseline, а не LLM. Он удобен для offline-демо и как точка сравнения.

Неподтверждённые предложения по умолчанию удаляются, а не только помечаются. Список удалённых отдаётся в
`Draft.unsupported_sentences` и показывается в UI.

`ArticleHit` содержит только `kb_id/title/score`, поэтому UI отдельно читает KB, чтобы показать шаги статьи. В `Draft`
нет поля с именем бэкенда, и UI показывает выбранный бэкенд в боковой панели.

## Зависимости

Всё есть в `requirements.txt`. `httpx` нужен `fastapi.testclient` для тестов API. В Colab используются `torch`,
`transformers`, `accelerate`, `bitsandbytes` и `rank-bm25`. Локально на CPU хватает `pydantic`, `pyyaml`, `rank-bm25`,
`fastapi` и `httpx`, для сервера и UI нужны `uvicorn` и `streamlit`. `python-dotenv` необязателен, он читает `HF_TOKEN`
из `.env`. `sentence-transformers` генерации не нужен, NLI идёт через `transformers`.

В FastAPI 0.165 встроенная телеметрия OpenTelemetry падает на `opentelemetry-api 1.46`: у `get_logger()` поменялась
сигнатура. Поэтому в `api/main.py` сигнал `logs` телеметрии отключён (`telemetry={"logs": False}`, с фолбэком для старых
версий FastAPI).

## Ограничение eval-набора

`expected_kb_ids` в eval-наборе указывают на статьи фикстуры `tests/fixtures/generation_kb_sample.jsonl`, и
`eval.kb_path` смотрит туда же. Генерация оценена на этих 12 статьях со встроенным BM25, а не на реальной KB из
`kb/kb.jsonl`. Чтобы перевести оценку на реальную KB, нужно для каждого отвечаемого примера найти кандидатов (top-5) и
вручную сверить их по `sub_intents` и шагам:

```python
from triage.generation.evaluate import load_eval_set
from triage.generation.kb_utils import load_kb_articles, build_retriever
arts = load_kb_articles("kb/kb.jsonl"); r = build_retriever("p4", "kb/kb.jsonl", arts)
for ex in load_eval_set("data/eval/generation_eval.jsonl"):
    if ex["answerable"]:
        print(ex["id"], ex["text"], [(h.kb_id, h.title) for h in r.search(ex["text"], k=5)])
```

Затем записать правильные `expected_kb_ids` (статей может быть несколько) и проверить неотвечаемые: если в реальной KB
есть статья по теме (например, про магазины), пример переводится в отвечаемые или заменяется. После этого в
`configs/generation.yaml` ставится `eval.kb_path: kb/kb.jsonl` и `eval.retriever: p4`, правится тест
`test_eval_set_is_consistent` (он сверяет id с фикстурой) и заново запускается ноутбук 40.
