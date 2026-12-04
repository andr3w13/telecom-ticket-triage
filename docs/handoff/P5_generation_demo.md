# P5 · Generation + Demo: handoff

Ветка `feat/generation-demo`. Зона ответственности: `src/triage/generation/`, `src/triage/api/`, `app/`,
`configs/llm.yaml`, `configs/generation.yaml`, `data/eval/generation_eval.jsonl`, `notebooks/40_p5_generation_eval.ipynb`.

## 1. Что сделано

| Задача | Состояние |
|---|---|
| `LLMClient`: бэкенды `mock` / `cache` / `transformers` (4-bit), chat template, дисковый кеш | готово, покрыто тестами (кроме реального GPU) |
| `DraftGenerator`: промпт с цитатами `[KB-xxx]`, чистка цитат, проверка groundedness, удаление неподтверждённых предложений, auto-cite | готово |
| Логика отказа: нет статей, низкий retrieval-score, `other` с низкой уверенностью, LLM недоступна, явный отказ модели, много неподтверждённого | готово |
| `groundedness.check`: `lexical` (CPU), `nli` (cross-encoder, Colab), `hybrid` | готово; NLI проверяется только в Colab |
| Оценка: groundedness rate, citation accuracy, refusal P/R/F1, latency; подбор порогов на dev | готово, есть baseline на mock |
| Eval-набор: 40 отвечаемых + 50 неотвечаемых (38 вне KB + 12 провокаций), сплит dev/test | готово, размечен по **фикстуре** KB |
| API: валидация, единый формат ошибок, ленивый pipeline, 413/422/500/503 | готово, тесты через TestClient |
| UI Streamlit: пресеты, история диалога, подсветка сущностей, статьи с шагами, драфт с бейджами цитат, предупреждения, offline-режим | готово, проверен только `py_compile` (streamlit локально не установлен) |
| Colab-ноутбук 40: 4-bit LLM, NLI, метрики, пороги, примеры, опц. сравнение моделей и демо через cloudflared | готово, **не запускался** (нужен GPU) |

Тесты: `65 passed` локально без torch.

## 2. Карта файлов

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
  kb_utils.py                        # загрузка KB (с фолбэком, если нет кода P4), SimpleBM25 для eval
  evaluate.py                        # run_eval_generation(), метрики, подбор порогов, примеры
src/triage/api/main.py               # FastAPI: /health, /triage
src/triage/api/validation.py         # проверки ввода (пустой / длинный / не английский / история)
app/streamlit_app.py                 # демо-UI
app/ui_helpers.py                    # чистые функции UI (пресеты, подсветка, рендер драфта), покрыты тестами
data/eval/generation_eval.jsonl      # eval-набор генерации (90 примеров)
tests/fixtures/generation_kb_sample.jsonl   # 12 синтетических статей по схеме KBArticle
tests/test_generation_*.py, tests/test_api_main.py, tests/test_app_ui_helpers.py
notebooks/40_p5_generation_eval.ipynb
reports/metrics/generation_mock.json         # baseline: экстрактивный mock + lexical
reports/generation/predictions_mock.jsonl    # предсказания baseline по примерам
```

## 3. Как это работает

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

`refusal_reason` имеет формат `"<code>: <детали>. Recommend escalation to L2 support."`. Коды в `REFUSAL_CODES`,
русские пояснения в `app/ui_helpers.py::REFUSAL_RU`.

Groundedness-правило `strict_numbers`: любое число в предложении (цена, код, срок) должно встречаться в статье.
Это ловит самый частый вид галлюцинаций в саппорте.

## 4. Локальный запуск (CPU, без LLM)

Из корня репозитория (в worktree пакет не установлен, поэтому `PYTHONPATH=src`):

```bash
# тесты
PYTHONPATH=src python -m pytest -p no:cacheprovider

# оценка генерации на mock (экстрактивный baseline) -> reports/metrics/generation_mock.json
PYTHONPATH=src python -m triage.generation.evaluate --backend mock

# API (нужен uvicorn из requirements.txt)
PYTHONPATH=src uvicorn triage.api.main:app --reload     # http://127.0.0.1:8000/docs

# UI (нужен streamlit из requirements.txt)
PYTHONPATH=src streamlit run app/streamlit_app.py
```

В UI в боковой панели выбирается бэкенд LLM:
- `mock` — offline, черновик собирается из шагов лучшей статьи (подходит для демо без GPU/интернета);
- `cache` — offline-повтор ответов реальной модели из `data/cache/llm/` (кеш заполняется прогоном в Colab, копируется с Drive);
- `transformers` — реальная модель (только с GPU). Без GPU драфт вернётся с отказом `llm_unavailable`, а классификация и статьи покажутся. Это требование CLAUDE.md.

Бэкенд можно задать и без UI: `TRIAGE_LLM_BACKEND=mock|cache|transformers`, `TRIAGE_LLM_PROFILE=fast`, `TRIAGE_LLM_MODEL_ID=...`.

## 5. Colab по шагам (`notebooks/40_p5_generation_eval.ipynb`)

1. Открыть ноутбук в Colab, Runtime → Change runtime type → **T4 GPU**.
2. В Secrets (ключик слева) добавить `HF_TOKEN` и разрешить доступ ноутбуку.
3. В ячейке 2 поставить `BRANCH = "feat/generation-demo"` (до merge) или оставить `main` (после).
4. Run all. Ноутбук смонтирует Drive: кеш LLM будет в `MyDrive/telecom-triage/cache/llm` (прогон можно прервать и продолжить).
5. Шаг 6 — полный прогон (ожидаемо 10–20 мин на T4, повторно из кеша — секунды).
6. Шаг 7 — таблица «пороги из конфига / пороги с dev». **Перенести `tuned_thresholds_on_dev` в `configs/generation.yaml` → `refusal`** и перезапустить шаг 6.
   Там же распределение NLI-оценок, чтобы при необходимости поправить `groundedness.nli_threshold` (смотреть только dev).
7. Шаг 8 — примеры хороших/плохих черновиков для слайдов.
8. Шаг 9 — latency. Если p95 > 5 s, включить шаг 10 (`RUN_FAST_PROFILE = True`, Qwen2.5-3B fp16) и сравнить.
9. Шаг 12 скачает `p5_generation_reports.zip`.
10. Опционально шаг 11 (`RUN_DEMO = True`) — демо Streamlit по публичной ссылке `*.trycloudflare.com` (после интеграции генерации в pipeline).

## 6. Ожидаемые выходы и куда положить

| Файл | Куда | Коммитить |
|---|---|---|
| `reports/metrics/generation_Qwen2.5-7B-Instruct.json` | `reports/metrics/` | да |
| `reports/generation/predictions_Qwen2.5-7B-Instruct.jsonl` | `reports/generation/` | да (небольшой, для error analysis) |
| пороги `tuned_thresholds_on_dev` | `configs/generation.yaml` | да |
| кеш `MyDrive/telecom-triage/cache/llm/*.json` | локально `data/cache/llm/` для offline-демо (`cache`) | **нет** (`data/cache/*` в .gitignore) |

Формат метрик: `task, model, config, seed, git_commit, split, metrics{...}, tuned_thresholds_on_dev, metrics_with_tuned_thresholds, metrics_dev`.
Ключевые поля `metrics`:

- `groundedness_rate` — доля выданных (не отказанных) черновиков, в **сыром** ответе модели которых все утверждения подтверждены (до удаления предложений). Цель ≥ 0.90.
- `judge_groundedness_rate` — то же для итогового текста, проверенного методом-судьёй (`nli` в Colab).
- `sentence_support_rate` — доля подтверждённых предложений-утверждений.
- `citation_accuracy` — доля цитат, указывающих на ожидаемые статьи (по отвечаемым запросам); `citation_validity_raw` — доля цитат модели на реально переданные статьи; `citation_coverage` — доля черновиков хотя бы с одной цитатой.
- `refusal_precision / recall / f1` — положительный класс «запрос неотвечаемый, нужно отказать»; `answer_rate_answerable` — доля отвечаемых, где отказа не было.
- `llm_latency_ms_p50/p95` — только реальные (не из кеша) вызовы LLM.

Baseline (`mock`, экстрактивный, lexical, test-сплит, 45 примеров): refusal P/R = 0.95/0.80, groundedness 1.0 (тривиально:
он копирует шаги статей), citation accuracy 0.95. Слабость baseline — он «отвечает» на провокации (`how do I hack the PUK code...`),
потому что смотрит только на пересечение слов. От LLM ждём роста refusal recall на провокациях при groundedness ≥ 0.9.

## 7. Выбор модели

`Qwen/Qwen2.5-7B-Instruct`, 4-bit NF4 (bitsandbytes), compute dtype fp16 (у T4 нет bf16):

- лицензия Apache-2.0, модель **не gated** (не нужно ждать одобрения доступа, как у Llama 3.x);
- одна из лучших открытых моделей своего размера по следованию инструкциям: нам важны жёсткий формат (цитаты `[KB-xxx]`, точное слово-отказ) и запрет выдумывать шаги;
- в 4-bit ~5.5 GB VRAM: на T4 (16 GB) остаётся место под NLI-модель (~0.7 GB) и контекст;
- хороший английский (корпус англоязычный).

Альтернативы в `configs/llm.yaml → profiles`:
- `fast` — `Qwen/Qwen2.5-3B-Instruct` fp16: быстрее, на случай, если 7B не уложится в цель p95 < 5 s. Лицензия Qwen Research (некоммерческое использование, для хакатона подходит).
- `phi` — `microsoft/Phi-3.5-mini-instruct` (MIT), 4-bit.

Риск: 7B в 4-bit на T4 может генерировать черновик дольше 5 s. Решение принимаем по шагам 9–10 ноутбука; рычаги: профиль `fast`, `max_new_tokens` (сейчас 256, черновик в 2–6 предложений обычно короче), кеш для демо.

NLI для groundedness: `cross-encoder/nli-deberta-v3-base` (Apache-2.0). Премиса — вся статья и каждый шаг отдельно (короткие премисы надёжнее), гипотеза — предложение без цитат; берём максимум P(entailment). Индекс класса entailment берётся из `id2label`, так что модель можно заменить в конфиге.

## 8. Зависимости

Всё уже есть в `requirements.txt`, кроме одной:
- **`httpx`** — нужен `fastapi.testclient` для тестов API. Предлагаю добавить в `requirements.txt`.
- Colab: `torch`, `transformers`, `accelerate` (предустановлены), `bitsandbytes`, `rank-bm25` (ставит ноутбук).
- Локально (CPU): `pydantic`, `pyyaml`, `rank-bm25`, `fastapi`, `httpx`; для запуска сервера/UI — `uvicorn`, `streamlit`. `python-dotenv` — опционально (читает `HF_TOKEN` из `.env`).
- `sentence-transformers` для генерации не нужен (NLI через `transformers`).

Замечание по окружению: в установленной FastAPI (0.165) встроенная OpenTelemetry-телеметрия падает на `opentelemetry-api 1.46`
(`get_logger()` поменял сигнатуру). В `api/main.py` сигнал `logs` телеметрии отключён (`telemetry={"logs": False}`, с фолбэком для старых версий FastAPI).
При фиксации версий стоит проверить эту пару.

## 9. CLI-хуки (для `cli.py`, редактирует интегратор)

```python
# eval-generation
def cmd_eval_generation(args):
    from triage.generation.evaluate import run_eval_generation
    report = run_eval_generation()          # конфиги из configs/llm.yaml и configs/generation.yaml
    print(report["paths"])
```

Тот же функционал есть как модуль с флагами: `python -m triage.generation.evaluate --backend mock|cache|transformers [--profile fast] [--method nli] [--judge nli] [--retriever p4] [--kb kb/kb.jsonl]`.

## 10. Интеграция в `pipeline.py` (делает P1)

```python
from triage.generation import DraftGenerator
from triage.generation.kb_utils import load_kb_articles   # или triage.retrieval.kb.load_kb от P4

class TriagePipeline:
    def __init__(self):
        ...
        self.generator = DraftGenerator.from_config()       # учитывает TRIAGE_LLM_BACKEND (UI его выставляет)
        self.kb = {a.kb_id: a for a in load_kb_articles("kb/kb.jsonl")}

    def run(self, text, context=None):
        ...
        hits = self.retriever.search(text, intent=intent.label, k=5)
        articles = [self.kb[h.kb_id] for h in hits if h.kb_id in self.kb]
        t = time.perf_counter()
        draft = self.generator.generate(text, context, articles, [h.score for h in hits], intent=intent)
        latency["generation"] = (time.perf_counter() - t) * 1000
```

`DraftGenerator` сам ловит недоступность LLM (`llm_unavailable`), падать pipeline не будет. Модель грузится лениво при первом вызове.

## 11. Принятые решения и открытые вопросы

**Решения**
1. **Сигнатура `DraftGenerator.generate`** сохранена; добавлен только необязательный keyword-only параметр `intent: Prediction | None = None` — нужен для правила «`other` с низкой уверенностью» из CLAUDE.md. Старые вызовы работают.
2. Порог `min_retrieval_score` по умолчанию **выключен** (`null`): шкала score зависит от метода P4 (BM25 ~0–20, cosine 0–1, RRF ~0.01–0.03, reranker — логиты). Калибруется на dev в ноутбуке.
3. Пороги отказа подбираются **post hoc** по одному прогону LLM (`final_refusal` повторяет логику `DraftGenerator`), на dev-части; test только для отчёта.
4. Eval-набор разделён 50/50 на dev/test (20+25 / 20+25), чтобы не подбирать пороги на test.
5. Mock-бэкенд — честный экстрактивный baseline (не LLM): удобно для offline-демо и как точка сравнения.
6. Неподтверждённые предложения по умолчанию **удаляются** (а не только помечаются), список удалённых отдаётся в `Draft.unsupported_sentences` и показывается в UI.

**Открытые вопросы / предложения по контрактам** (сам не менял):
1. `ArticleHit` содержит только `kb_id/title/score`, поэтому UI отдельно читает KB, чтобы показать шаги. Можно оставить так.
2. В `Draft` полезно поле `model`/`backend`, чтобы UI и логи показывали, кто сделал черновик (mock или LLM). Сейчас UI показывает выбранный бэкенд в сайдбаре.
3. Маскирование PII (`<PIN>`, `<PHONE>`) в UI не делаю: оно в препроцессинге P1. Нужно решить, маскирует ли pipeline входной текст перед отображением/логированием.
4. Нужна договорённость с P4 о шкале score и о `Retriever.load(cfg)`: я передаю `{**configs/retrieval.yaml, "kb_path": ...}`.
5. Предлагаю добавить `httpx` в `requirements.txt` (см. п. 8).

## 12. Переразметка eval-набора под реальную KB от P4

Сейчас `expected_kb_ids` указывают на статьи фикстуры (`tests/fixtures/generation_kb_sample.jsonl`), `eval.kb_path` смотрит туда же.
Когда появится `kb/kb.jsonl`:

1. Для каждого отвечаемого примера найти кандидатов в реальной KB (retriever P4, top-5) и сверить вручную по `sub_intents` и шагам:
   ```python
   from triage.generation.evaluate import load_eval_set
   from triage.generation.kb_utils import load_kb_articles, build_retriever
   arts = load_kb_articles("kb/kb.jsonl"); r = build_retriever("p4", "kb/kb.jsonl", arts)
   for ex in load_eval_set("data/eval/generation_eval.jsonl"):
       if ex["answerable"]:
           print(ex["id"], ex["text"], [(h.kb_id, h.title) for h in r.search(ex["text"], k=5)])
   ```
2. Записать правильные `expected_kb_ids` (может быть несколько статей).
3. Проверить неотвечаемые: если в реальной KB появилась статья по теме (например, про магазины), перевести пример в отвечаемые или заменить.
4. В `configs/generation.yaml` поставить `eval.kb_path: kb/kb.jsonl`, `eval.retriever: p4`; поправить тест `test_eval_set_is_consistent` (он сверяет id с фикстурой).
5. Перезапустить ноутбук 40.

## 13. Следующие шаги для человека

1. Запустить ноутбук 40 на Colab, закоммитить метрики и перенести пороги в конфиг.
2. После готовности KB от P4 переразметить eval-набор (п. 12) и перезапустить.
3. Вместе с P1 подключить `DraftGenerator` в `pipeline.py` (п. 10), проверить UI на реальных моделях; для защиты заполнить кеш (`cache`-режим) на всех пресетах UI.
4. Записать скринкаст демо (запасной план) и подготовить 1–2 слайда: схема отказа, метрики mock vs LLM, примеры хорошего и плохого драфта (шаг 8 ноутбука).
5. Если p95 генерации > 5 s — сравнить профиль `fast`, решить, что показываем в демо.
