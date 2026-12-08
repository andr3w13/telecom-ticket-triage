# P1 — тимлид + Data Lead

Зона: `src/triage/data/`, `src/triage/labeling/`, `src/triage/pipeline.py`, `src/triage/cli.py`, конфиги данных,
гайдлайны, README, сборка презентации и видео.
Подробности: [handoff/P1_data.md](../handoff/P1_data.md).

## Что уже есть

- **Данные и EDA.** Загрузка с HF, CSV → parquet, EDA. Отчёт лежит в [docs/eda.md](../eda.md), графики в
  `notebooks/00_p1_eda.ipynb`.
- **Таксономия v1 утверждена.** 16 intent, 47 sub-intent (ревизия 1.1: редкие классы слиты, см. `v1_merges`), файл `configs/taxonomy.yaml`.
  Новые intent: `equipment`, `digital_services`, `security_fraud`. Intent `number_porting` убран.
  Как старые классы переходят в новые, описано в блоке `v0_to_v1`.
- **Сэмпл для разметки.** Файл `data/processed/unlabeled_sample.jsonl`: 4500 реплик клиентов из 2500 диалогов.
  Из них 3900 идут на silver и 600 кандидатов на gold.
- **Код LLM-разметки** (промпт, валидация JSON, ретраи, кеш с продолжением) и Colab-ноутбук
  `notebooks/01_p1_llm_labeling.ipynb`. Модель Qwen2.5-7B-Instruct в 4-bit. **Ноутбук ещё не запускался.**
- **Gold.** Генерация листов, импорт, Cohen's κ, адъюдикация.
  - 150 строк на человека: 90 своих плюс 60 общих.
  - В строках пересечения LLM-метки не предзаполнены (`blind_overlap`), чтобы κ получился честным.
- **Сплиты по `conversation_id`**, seed 42. В test идёт только gold.
- **Интеграция.**
  - `pipeline.py` собирает все модули; если модуль не загрузился, использует запасной вариант.
  - CLI выполняет все команды команды (`python -m triage.cli --help`).
  - Маскирование PII стоит на входе пайплайна.

## Что делать дальше

1. **[блокер для P2/P3] Запустить `01_p1_llm_labeling.ipynb` в Colab (T4).**
   - Обычный режим занимает 2.5–4 ч.
   - Если сессия оборвётся, перезапустите ноутбук: кеш на Drive продолжит с места остановки.
   - Режим vLLM занимает 40–60 мин, но может не завестись.
   - На выходе `p1_silver_labels.zip`. Файл `silver_labeled.jsonl` положить в `data/processed/`, кеш оставить на Drive.
2. Просмотреть 30–50 silver-меток глазами. Особое внимание: `equipment`, `device_support` и `digital_services`
   легко перепутать.
3. `python -m triage.cli split` создаёт `train/val.jsonl`. Закоммитить и сообщить P2 и P3.
4. `python -m triage.cli gold-export` создаёт `data/annotation/batch_1..5.csv`. Раздать листы команде.
5. Собрать заполненные листы и запустить `gold-import`, получится κ и `disagreements.csv`.
   Заполнить `adjudication.csv`, повторить `gold-import`, затем `split --final`, получится настоящий `test.jsonl`.
6. ~~Решить по редким sub-intent~~ — сделано 08.12: ревизия таксономии 1.1, 12 классов с < 12 примерами слиты в соседние.
   Старые имена переводятся автоматически (`merge_sub_intent`), перезапуск LLM не нужен.
7. После Colab-прогонов P2–P5: переключить конфиги демо на обученные модели и прогнать `eval-all`.
   Заполнить сводную таблицу результатов.
8. README: подход, результаты, запуск, ссылки на веса. Раздел ограничений:
   - синтетический корпус;
   - LLM-метки;
   - KB написал один автор.
9. Чистый прогон с нуля по README на чужой машине. Его делает не автор кода.
10. Презентация, сценарий видео, репетиция защиты.

## Что отдаёшь другим

- P2, P3: `train.jsonl`, `val.jsonl`, позже `test.jsonl`.
- P4: gold test для `data/eval/retrieval_test.jsonl`.
- Всем: листы gold-разметки.
