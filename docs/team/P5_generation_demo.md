# P5 — LLM / Backend Engineer: генерация, API, демо

Зона: `src/triage/generation/`, `src/triage/api/`, `app/`, `configs/llm.yaml`, `configs/generation.yaml`,
`data/eval/generation_eval.jsonl`, `notebooks/40_p5_generation_eval.ipynb`.
Подробности: [handoff/P5_generation_demo.md](../handoff/P5_generation_demo.md).

## Что уже есть

- **`LLMClient`** с бэкендами:
  - `mock`: экстрактивный, работает offline;
  - `cache`: повторяет ответы реальной модели из кеша;
  - `transformers`: Qwen2.5-7B-Instruct в 4-bit, только GPU.

  Есть дисковый кеш ответов.
- **`DraftGenerator`**: черновик с цитатами `[KB-xxx]`, проверка groundedness, удаление неподтверждённых предложений.
  - Groundedness проверяется тремя способами: `lexical` (на CPU), `nli` и `hybrid`.
  - Правило strict numbers: каждое число в черновике должно встречаться в статье.
  - Отказ, если:
    - нет статей или score низкий;
    - intent `other` с низкой уверенностью;
    - LLM недоступна;
    - модель сама отказалась;
    - слишком много неподтверждённого.
- **API** FastAPI (`/health`, `/triage`) с валидацией ввода: пустой, слишком длинный, не на английском.
- **UI** на Streamlit (`app/streamlit_app.py`):
  - пресеты, история диалога, подсветка сущностей;
  - статьи, черновик с бейджами цитат;
  - offline-режим.
- Генератор подключён в `pipeline.py`. Сейчас демо работает на `mock`: например, для кражи телефона получается
  grounded-черновик со ссылкой на [KB-098].
- Eval-набор: 90 примеров, 40 с ответом и 50 без. **Ожидаемые статьи пока указывают на тестовую фикстуру,
  а не на реальную KB.**
- Baseline на mock: refusal P/R = 0.95/0.80, citation accuracy 0.95.
- Colab-ноутбук и UI на реальной LLM **ещё не запускались.**

## Что делать дальше

1. **Переразметить eval-набор под реальную KB** (`kb/kb.jsonl`, 120 статей), процедура в handoff, §12:
   - для каждого примера с ответом найти top-5 статей поиском P4 и вписать правильные `expected_kb_ids`;
   - проверить, не появилась ли в реальной KB статья для примеров «без ответа»;
   - в `configs/generation.yaml` поставить `eval.kb_path: kb/kb.jsonl`, `eval.retriever: p4`;
   - поправить тест `test_eval_set_is_consistent`.
2. Проверить UI локально: `streamlit run app/streamlit_app.py` и API: `uvicorn triage.api.main:app`.
   Оба должны работать через общий `TriagePipeline`.
3. **Colab (T4):** `notebooks/40_p5_generation_eval.ipynb` → Run all, около 10–20 минут.
   - Перенести `tuned_thresholds_on_dev` в `configs/generation.yaml → refusal`.
   - Взять порог score от P4.
   - Перезапустить ноутбук.
   - Результат приходит в `p5_generation_reports.zip`. Метрики закоммитить, кеш LLM скопировать с Drive
     в `data/cache/llm/`, но не коммитить.
4. Если p95 генерации больше 5 s, сравнить профиль `fast` (Qwen2.5-3B) и решить, что показываем.
5. **Подготовка демо к защите:**
   - заполнить кеш LLM на всех пресетах UI, чтобы демо работало offline в режиме `cache`;
   - записать запасной скринкаст;
   - live-демо в видео за тобой.
6. Слайды:
   - схема отказа;
   - метрики mock против LLM;
   - примеры хорошего и плохого черновика (шаг 8 ноутбука).

## Цели

Groundedness ≥ 0.90. Посчитать citation accuracy и refusal precision/recall. p95 с генерацией < 5 s.

## Зависимости

От P4: метод поиска и порог score. От P1: интеграция в pipeline уже сделана.
Если меняешь `TriageResult`, сначала обсуди с командой.
