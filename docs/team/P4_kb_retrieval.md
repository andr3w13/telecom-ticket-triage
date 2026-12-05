# P4 — Search Engineer: база знаний и поиск

Зона: `kb/`, `src/triage/retrieval/`, `configs/retrieval.yaml`, `data/eval/retrieval_dev.jsonl`,
`notebooks/30_p4_retrieval_eval.ipynb`.
Подробности: [handoff/P4_kb_retrieval.md](../handoff/P4_kb_retrieval.md).

## Что уже есть

- **База знаний: 120 синтетических статей** по таксономии v1, покрыты все sub-intent, кроме `other`.
  - Статьи редактируются в `kb/source/*.yaml`, `python -m triage.cli build-kb` собирает из них `kb/kb.jsonl`.
  - Покрытие описано в `kb/COVERAGE.md`.
  - 13 тем специально оставлены без статей (`kb/source/not_covered.yaml`). На них проверяем отказ.
- **Retriever**: BM25, dense (bge), hybrid (RRF), cross-encoder reranker и мягкий буст по intent.
  Score нормирован в [0, 1].
- **Dev-набор**: 397 запросов, из них 26 без ответа в KB.
- **BM25 на dev**: R@5 = 0.960, MRR@10 = 0.848; с gold intent R@5 = 0.976.
  Цель R@5 ≥ 0.90 уже достигнута на dev.
- Подключено в `pipeline.py`. Intent передаётся в поиск только при уверенности ≥ 0.5.
- Dense, hybrid и reranker проверены только на фейковых моделях. **Colab-ноутбук ещё не запускался.**

## Что делать дальше

1. **Colab (T4), данные P1 не нужны, можно сразу:** `notebooks/30_p4_retrieval_eval.ipynb` → Run all,
   около 10–15 минут. Результат приходит в `p4_retrieval_reports.zip`. Распаковать в `reports/`, закоммитить.
2. Последняя ячейка печатает рекомендуемые настройки: `method`, веса hybrid, буст, reranker.
   Перенести их в `configs/retrieval.yaml`.
   Если p95 с reranker на CPU больше ~250 ms, выключить reranker или взять `bge-small`.
3. Передать P5 метод и `suggested_threshold`. Для BM25 сейчас порог 0.413, при смене метода его нужно пересчитать.
   Это стартовое значение для `configs/generation.yaml → refusal.min_retrieval_score`.
4. Когда P1 сделает gold test, собрать `data/eval/retrieval_test.jsonl`. Процедура описана в handoff, §6.
   Посчитать финальные метрики дважды: с gold intent и с intent от классификатора P2.
   **На test ничего не подбирать.**
5. Помочь P5 переразметить eval-набор генерации под реальную KB (`expected_kb_ids`).
6. Слайды:
   - сравнение методов;
   - устойчивость к ошибкам intent: мягкий буст или жёсткий фильтр;
   - распределение score для запросов с ответом и без;
   - 2–3 ошибки поиска.

## Честные ограничения (для защиты)

- Статьи и перефразы писал один человек, поэтому метрики BM25 на перефразах завышены.
- Параметры подобраны на том же dev.
- Финальная проверка будет на gold test.
