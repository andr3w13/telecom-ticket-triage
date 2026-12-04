# Handoff P1 (Data Lead): данные, EDA, разметка, сплиты

Ветка `feat/data-labeling`. Документ для интегратора и для человека, который продолжит работу P1.

## 1. Что сделано

- **Загрузка данных:** скачивание с HF (для Colab), потоковая конвертация CSV → parquet (пик памяти небольшой, ~7 с на весь файл), загрузчик диалогов с сортировкой по времени и `turn_idx`.
- **EDA:** агрегаты по всему корпусу + статистика на 20k диалогов + ручное чтение ~300 диалогов. Итог — `docs/eda.md`, таблицы `reports/figures/eda_*.csv`, ноутбук с графиками `notebooks/00_p1_eda.ipynb`.
- **Таксономия v1** (`configs/taxonomy.yaml`, `status: proposed`): +3 intent (`equipment`, `digital_services`, `security_fraud`), −`number_porting`, правки sub-intent. Описания классов лежат в том же файле и используются в промпте.
- **Препроцессинг:** `mask_pii`, `normalize_text`, фильтр информативности `turn_category`, keyword-предразметка `prelabel`.
- **Сэмпл:** `data/processed/unlabeled_sample.jsonl` — 4500 реплик клиента с контекстом из 2500 диалогов: 3900 silver (1900 диалогов) + 600 gold-кандидатов (600 других диалогов, по одной реплике).
- **LLM-разметка (код + Colab-ноутбук, сам прогон не делался):** промпт по таксономии и гайдлайнам P1+P3, JSON-схема, парсер/валидатор, повтор при невалидном JSON, char-спаны сущностей кодом, resume-кеш. Ноутбук `notebooks/01_p1_llm_labeling.ipynb`.
- **Gold:** генерация листов для 5 аннотаторов, импорт, Cohen's κ, `disagreements.csv`, адъюдикация, отчёт «LLM vs gold». Проверено на мини-фикстуре в тестах (реальные листы появятся после silver).
- **Сплиты:** train/val из silver (StratifiedGroupKFold по `conversation_id`, ~15% val, seed 42), test = только gold; проверка утечек.
- **Гайдлайны:** `docs/annotation_guidelines.md` (intent с реальными примерами, пограничные случаи, процесс gold; NER/urgency/sentiment — ссылки на `docs/guidelines_ner_urgency.md` P3, правила приняты без изменений).
- **Тесты:** `tests/test_p1_*.py` (56 тестов: PII, фильтр, предразметка, сэмплинг без пересечений, сплиты без утечки, спаны, валидатор, retry/resume с фейковой LLM, листы и κ).

## 2. Карта файлов

| Файл | Что это |
|---|---|
| `configs/data.yaml` | пути (raw/interim/processed/annotation), фильтр, пул, параметры сэмпла, сплита, аннотации |
| `configs/taxonomy.yaml` | таксономия v1 + описания + `v0_to_v1` |
| `configs/labeling.yaml` | модель, backend, батч, ретраи, `prompt_version`, пути кеша/выхода |
| `src/triage/data/io.py` | `download_raw`, `csv_to_parquet`, `ensure_parquet`, `load_turns`, `read_jsonl`/`write_jsonl`, хук `run_data` |
| `src/triage/data/preprocess.py` | `mask_pii`, `normalize_text`, `preprocess`, `turn_category`, `is_informative` |
| `src/triage/data/prelabel.py` | keyword-правила `RULES`, `prelabel`, `prelabel_intent` |
| `src/triage/data/eda.py` | `corpus_aggregates`, `sample_stats`, `print_dialogs`, хук `run_eda` |
| `src/triage/data/sample.py` | `candidate_table`, `build_candidates`, `allocate`, `select_sample`, `attach_context`, хук `run_sample` |
| `src/triage/data/split.py` | `make_splits`, `check_no_leakage`, хук `run_split` |
| `src/triage/labeling/prompt.py` | системный промпт, few-shot (написаны вручную, не из gold), `json_schema` |
| `src/triage/labeling/parse.py` | `extract_json`, `validate_label`, `entities_to_spans` |
| `src/triage/labeling/llm_label.py` | `LabelCache`, `TransformersBackend`, `VLLMBackend`, `label_records`, `build_silver`, хук `run_label` |
| `src/triage/labeling/gold.py` | листы разметки, импорт, κ, адъюдикация, LLM-vs-gold; хуки `run_annotation_export`, `run_gold_import` |
| `notebooks/build_p1_notebooks.py` | генератор ноутбуков (nbformat + validate) |
| `notebooks/00_p1_eda.ipynb`, `notebooks/01_p1_llm_labeling.ipynb` | графики EDA; разметка в Colab |
| `data/processed/unlabeled_sample.jsonl` | сэмпл для разметки (коммитится) |
| `reports/figures/eda_*.csv`, `eda_summary.json` | таблицы EDA (коммитятся; PNG рисует ноутбук 00) |
| `docs/eda.md`, `docs/annotation_guidelines.md` | отчёт EDA, гайдлайны |
| `tests/test_p1_preprocess.py`, `tests/test_p1_sample_split.py`, `tests/test_p1_labeling.py` | тесты |

Формат строки `unlabeled_sample.jsonl`: поля контракта без меток (`id`, `conversation_id`, `turn_idx`, `context`, `text`) + `pre_label`, `pre_label_sub_intent`, `pre_label_source` (`turn`/`conversation`/`rule`/`none`), `turn_category`, `pool` (`silver`/`gold`).
Формат `silver_labeled.jsonl` / `train|val|test.jsonl`: контракт `LabeledExample` (раздел 6 CLAUDE.md) + служебные поля `pool`, `pre_label`, `llm_model` (gold: `annotator`, `needs_adjudication`). Pydantic-модель лишние поля игнорирует.

## 3. Локальный запуск (CPU, без LLM)

```bash
# из корня репозитория; сырые CSV в data/raw/ (или TRIAGE_RAW_DIR=путь/к/raw)
PYTHONPATH=src python -c "from triage.data.io import run_data; run_data(download=True)"  # скачать + parquet
PYTHONPATH=src python -m triage.data.eda       # ~1.5 мин, таблицы reports/figures/eda_*
PYTHONPATH=src python -m triage.data.sample    # ~4 мин, data/processed/unlabeled_sample.jsonl (детерминированно, seed 42)
PYTHONPATH=src python -m pytest -p no:cacheprovider tests/test_p1_*.py
PYTHONPATH=src python notebooks/build_p1_notebooks.py   # пересобрать ноутбуки
```

После того как CLI-хуки подключены, то же самое делается через `python -m triage.cli data|eda|sample|...` (см. раздел 6).

## 4. Colab: что запускать по шагам

1. Смёржить ветку (нужны код и `data/processed/unlabeled_sample.jsonl` в `main`, либо в ноутбуке поставить `BRANCH = "feat/data-labeling"`).
2. В Colab: секрет `HF_TOKEN` (значок ключа; модель открытая, токен не обязателен). Runtime → **T4 GPU**.
3. Открыть `notebooks/01_p1_llm_labeling.ipynb` → Run all. Ноутбук: проверка GPU → clone/checkout → `pip install -e .` + `bitsandbytes` → Google Drive → smoke-тест на 16 примерах → полный прогон → статистика → zip.
4. Время: backend `transformers` (Qwen2.5-7B-Instruct, 4-bit) — оценка **2.5–4 ч** на T4 (промпт ~3k токенов × 4500 примеров, prefill доминирует). Если сессия оборвалась — запустить заново, кеш на Drive (`MyDrive/telecom-triage/labeling/llm_labels_cache.jsonl`) продолжит с места остановки. Быстрее: `BACKEND = "vllm"` (+ раскомментировать `pip install vllm`) — AWQ, guided JSON, prefix caching, оценка 40–60 мин, но vLLM на T4 / в свежем Colab может не завестись; `"auto"` пробует vLLM и откатывается на transformers.
5. Ноутбук скачивает `p1_silver_labels.zip` (копия на Drive).

**Почему Qwen2.5-7B-Instruct:** открытая (Apache-2.0), лучшая в своём классе по следованию инструкциям и JSON среди моделей, помещающихся в T4; есть официальный AWQ-чекпойнт для vLLM. Запасной вариант — `Qwen/Qwen2.5-3B-Instruct` (быстрее, метки хуже), меняется в `configs/labeling.yaml`. `configs/llm.yaml` (P5, генерация) я не трогал; модели можно унифицировать, если P5 выберет ту же.

## 5. Что вернуть интегратору и куда положить

| Из zip | Куда | Коммитить? |
|---|---|---|
| `silver_labeled.jsonl` | `data/processed/silver_labeled.jsonl` | да |
| `llm_labels_cache.jsonl` | `data/cache/labeling/llm_labels.jsonl` | нет (в .gitignore; хранить на Drive — нужен для повторной сборки без LLM) |

Дальше локально (CPU):
1. `run_split()` → `train.jsonl`, `val.jsonl` и `test_silver_provisional.jsonl` (LLM-метки gold-пула — **только для отладки**, не тест). P2/P3 уже могут обучаться.
2. `run_annotation_export()` → `data/annotation/batch_1..5.csv`, раздать команде (инструкция в `docs/annotation_guidelines.md`, §6).
3. Собрать заполненные листы в `data/annotation/`, `run_gold_import()` → κ, `disagreements.csv`; тимлид заполняет `adjudication.csv`; повторный `run_gold_import()` → `data/processed/gold.jsonl` + `reports/metrics/labeling_agreement.json`.
4. Ещё раз `run_split()` → появится настоящий `test.jsonl` (= gold).

## 6. CLI-хуки (подключить в `cli.py`, я его не редактировал)

| Команда | Функция | Аргументы |
|---|---|---|
| `data` | `triage.data.io.run_data` | `download: bool = False`, `force: bool = False` |
| `eda` (новая) | `triage.data.eda.run_eda` | `n_conversations: int = 20000` |
| `sample` (новая) | `triage.data.sample.run_sample` | `force: bool = False` (пересобрать кеш кандидатов) |
| `label` | `triage.labeling.llm_label.run_label` | `limit`, `cache_path`, `backend`, `input_path`, `output_path` (только GPU/Colab) |
| `gold-export` (новая) | `triage.labeling.gold.run_annotation_export` | `blind_overlap: bool = False` |
| `gold-import` (новая) | `triage.labeling.gold.run_gold_import` | `strict: bool = True` |
| `split` | `triage.data.split.run_split` | `provisional_test: bool = True` |

## 7. Зависимости

Новых обязательных нет: `pandas`, `pyarrow`, `numpy`, `pyyaml`, `scikit-learn`, `huggingface_hub` (через `datasets`/`transformers` уже тянется, но лучше явно), `nbformat` (только генератор ноутбуков). Для Colab-разметки: `torch`, `transformers`, `accelerate`, `bitsandbytes` (есть в requirements.txt); опционально `vllm` (только в Colab, в requirements не добавлять — тянет свой torch). Предлагаю добавить в `requirements.txt`: `huggingface_hub`, `nbformat`. `matplotlib` нужен только ноутбуку 00 (есть в Colab).

## 8. Решения и открытые вопросы для тимлида

**Принятые решения**
1. Таксономия v1: 16 intent / 55 sub-intent, маппинг `v0_to_v1` в `taxonomy.yaml`. Обоснование — `docs/eda.md` §3–4.
2. Supplemental-файл (8.3k диалогов про отмену) в выборку не беру.
3. Gold — по одной реплике из 600 разных диалогов, стратифицирован (пол 20 на класс), а не естественное распределение; silver — 1–3 реплики на диалог.
4. Gold-листы: 150 строк на человека (90 своих + 60 пересечений; 10 пар × 15 = 150 общих строк). Это больше, чем 120 из CLAUDE.md: при 120 строках и 150 пересечениях gold был бы только 450. Хотите 120 — уменьшите `gold_candidates` до 450 в `data.yaml` и пересоберите сэмпл.
5. Листы предзаполнены LLM-метками (как договаривались) → κ и «LLM vs gold» оптимистичны (якорение). Опция `blind_overlap=True` убирает предзаполнение у строк пересечения.
6. Sentiment/urgency/NER — правила P3 без изменений (в т.ч. «любая жалоба на поломку = negative»). Для новых intent добавлены уточнения urgency (поломка аксессуара/приложения → medium, спам → medium, взлом → critical, опасение за приватность без инцидента → low) — в промпте и гайдлайнах; **P3, подтвердите**.
7. Маскирование имён — по шаблонам («my name is X») — имена в обращениях агента («Thank you, Alissa») не маскируются (синтетические, нужен NER). PIN определяется по контексту ключевых слов и по ответам «it's 1234».

**Открытые вопросы**
1. Утвердить v1 или слить `lost_stolen` → `security_fraud`, чтобы было 15 intent (ориентир задачи 10–15)?
2. Sub-intent с < 15 silver-примерами после разметки (вероятно `apn_settings`, `mms`, `top_up`, `device_blocking`, `outage`) — сливать на CP1?
3. Нужен ли `blind_overlap` для честного κ (времени на разметку больше)?

**Влияние на других участников**
- P3: `configs/routing.yaml` — добавить очереди для `equipment` (например `L1_device`), `digital_services` (`L1_vas`), `security_fraud` (`L2_security`), убрать `number_porting`; их тест «у каждого intent есть очередь» упадёт до этого.
- P4: статьи KB с `number_porting` и `puk_locked`/`esim_transfer` перевести по `v0_to_v1`; добавить статьи для трёх новых intent; тест P5 `sub_intents ⊆ taxonomy` упадёт на старых статьях.
- P2: классов стало 16; формат `taxonomy["intents"]` прежний.

## 9. Следующие шаги для человека

1. Прогнать `01_p1_llm_labeling.ipynb` в Colab, проверить 30–50 silver-меток глазами (особенно `equipment` vs `device_support` vs `digital_services`).
2. Решить вопросы из §8, при изменении таксономии — поднять `prompt_version` и переразметить (кеш старой версии игнорируется).
3. `run_split()` → отдать train/val P2 и P3.
4. Сгенерировать листы, провести gold-разметку (~2–2.5 ч на человека), импорт, адъюдикация, κ.
5. Для защиты: таблица κ и «LLM vs gold» из `reports/metrics/labeling_agreement.json`, графики из ноутбука 00, слайд про таксономию v0→v1.
