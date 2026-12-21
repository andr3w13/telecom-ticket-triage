# Данные и разметка

Код лежит в `src/triage/data/` и `src/triage/labeling/`. Модуль скачивает корпус, проводит EDA, строит выборку для разметки, размечает её через LLM (silver), собирает gold и делит данные на train/val/test.

## Что умеет модуль

Корпус скачивается с HF (это нужно для Colab), потом CSV потоково конвертируется в parquet. Пиковая память при этом небольшая, весь файл обрабатывается примерно за 7 с. Загрузчик диалогов сортирует реплики по времени и `turn_idx`.

EDA сделано в три слоя: агрегаты по всему корпусу, статистика на 20k диалогов и ручное чтение ~300 диалогов. Итог записан в `docs/eda.md`, таблицы лежат в `reports/figures/eda_*.csv`, графики строит ноутбук `notebooks/00_p1_eda.ipynb`.

По результатам EDA появилась таксономия v1 (`configs/taxonomy.yaml`). В ней три новых intent (`equipment`, `digital_services`, `security_fraud`), убран `number_porting` и поправлены sub-intent. Описания классов лежат в том же файле, их же использует промпт разметки.

Препроцессинг состоит из `mask_pii`, `normalize_text`, фильтра информативности `turn_category` и keyword-предразметки `prelabel`.

Выборка для разметки лежит в `data/processed/unlabeled_sample.jsonl`. Это 4500 реплик клиента с контекстом из 2500 диалогов: 3900 реплик для silver (1900 диалогов) и 600 gold-кандидатов (600 других диалогов, по одной реплике из каждого).

Для LLM-разметки есть промпт по таксономии и гайдлайнам, JSON-схема, парсер с валидатором и повтор запроса при невалидном JSON. Char-спаны сущностей считает код, а кеш позволяет продолжить прерванный прогон (resume). Разметка запускается в Colab из ноутбука `notebooks/01_p1_llm_labeling.ipynb`.

Для gold модуль генерирует листы для 5 аннотаторов, импортирует их обратно, считает Cohen's κ, пишет `disagreements.csv`, проводит адъюдикацию и строит отчёт «LLM vs gold». Логика проверена в тестах на мини-фикстуре.

Train и val берутся из silver (StratifiedGroupKFold по `conversation_id`, ~15% в val, seed 42), test состоит только из gold. После сплита проверяется, что утечек между частями нет.

Гайдлайны описаны в `docs/annotation_guidelines.md`: intent с реальными примерами, пограничные случаи и процесс gold. Для NER, urgency и sentiment там стоят ссылки на `docs/guidelines_ner_urgency.md`, эти правила взяты без изменений.

Тесты лежат в `tests/test_p1_*.py`, их 56. Они проверяют маскирование PII, фильтр, предразметку, сэмплинг без пересечений, сплиты без утечки, спаны, валидатор, retry/resume с фейковой LLM, листы и κ.

## Карта файлов

| Файл | Что это |
| --- | --- |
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
| `notebooks/00_p1_eda.ipynb`, `notebooks/01_p1_llm_labeling.ipynb` | графики EDA; разметка в Colab |
| `data/processed/unlabeled_sample.jsonl` | сэмпл для разметки (коммитится) |
| `reports/figures/eda_*.csv`, `eda_summary.json` | таблицы EDA (коммитятся; PNG рисует ноутбук 00) |
| `docs/eda.md`, `docs/annotation_guidelines.md` | отчёт EDA, гайдлайны |
| `tests/test_p1_preprocess.py`, `tests/test_p1_sample_split.py`, `tests/test_p1_labeling.py` | тесты |

В строке `unlabeled_sample.jsonl` есть поля размеченного примера без меток (`id`, `conversation_id`, `turn_idx`, `context`, `text`), а также `pre_label`, `pre_label_sub_intent`, `pre_label_source` (`turn`/`conversation`/`rule`/`none`), `turn_category` и `pool` (`silver`/`gold`).

Файлы `silver_labeled.jsonl` и `train|val|test.jsonl` следуют схеме `LabeledExample` из `src/triage/schemas.py`. Сверх неё в них есть служебные поля `pool`, `pre_label`, `llm_model`, а в gold ещё `annotator` и `needs_adjudication`. Pydantic-модель лишние поля игнорирует.

## Локальный запуск (CPU, без LLM)

```bash
# из корня репозитория; сырые CSV в data/raw/ (или TRIAGE_RAW_DIR=путь/к/raw)
PYTHONPATH=src python -c "from triage.data.io import run_data; run_data(download=True)"  # скачать + parquet
PYTHONPATH=src python -m triage.data.eda       # ~1.5 мин, таблицы reports/figures/eda_*
PYTHONPATH=src python -m triage.data.sample    # ~4 мин, data/processed/unlabeled_sample.jsonl (детерминированно, seed 42)
PYTHONPATH=src python -m pytest -p no:cacheprovider tests/test_p1_*.py
```

То же самое можно сделать через CLI: `python -m triage.cli data|eda|sample|...` (команды перечислены ниже).

## Silver-разметка в Colab

Runtime в Colab нужен с **T4 GPU**. Секрет `HF_TOKEN` (значок ключа) можно добавить, но модель открытая, так что токен не обязателен. Дальше открывается `notebooks/01_p1_llm_labeling.ipynb` и запускается Run all. Ноутбук проверяет GPU, клонирует репозиторий, ставит `pip install -e .` и `bitsandbytes`, подключает Google Drive, делает smoke-тест на 16 примерах, потом полный прогон, считает статистику и упаковывает результат в zip.

С backend `transformers` (Qwen2.5-7B-Instruct, 4-bit) прогон по оценке занимает 2.5–4 ч на T4. Промпт около 3k токенов, примеров 4500, и основное время уходит на prefill. Если сессия оборвалась, ноутбук запускается заново, и кеш на Drive (`MyDrive/telecom-triage/labeling/llm_labels_cache.jsonl`) продолжает с места остановки.

Есть вариант быстрее: `BACKEND = "vllm"` (и раскомментировать `pip install vllm`). Тогда используются AWQ, guided JSON и prefix caching, оценка 40–60 мин. Но vLLM на T4 или в свежем Colab может не завестись. Значение `"auto"` сначала пробует vLLM, а при ошибке откатывается на transformers.

В конце ноутбук скачивает `p1_silver_labels.zip`, копия остаётся на Drive.

Почему Qwen2.5-7B-Instruct: модель открытая (Apache-2.0), среди моделей, которые помещаются в T4, она лучше всех следует инструкциям и формату JSON, и у неё есть официальный AWQ-чекпойнт для vLLM. Запасной вариант — `Qwen/Qwen2.5-3B-Instruct`: быстрее, но метки хуже. Модель меняется в `configs/labeling.yaml`.

## Сборка gold и сплитов

Файлы из zip раскладываются так:

| Из zip | Куда | В git |
| --- | --- | --- |
| `silver_labeled.jsonl` | `data/processed/silver_labeled.jsonl` | да |
| `llm_labels_cache.jsonl` | `data/cache/labeling/llm_labels.jsonl` | нет (в .gitignore; хранится на Drive, нужен для повторной сборки без LLM) |

Дальше всё делается локально на CPU. Сначала `run_split()` пишет `train.jsonl`, `val.jsonl` и `test_silver_provisional.jsonl`. В последнем лежат LLM-метки gold-пула, он нужен **только для отладки** и тестом не является. Потом `run_annotation_export()` создаёт листы `data/annotation/batch_1..5.csv` для аннотаторов (инструкция в `docs/annotation_guidelines.md`, §6). Заполненные листы складываются в `data/annotation/`, и `run_gold_import()` считает κ и пишет `disagreements.csv`. Спорные строки решаются в `adjudication.csv`, повторный `run_gold_import()` создаёт `data/processed/gold.jsonl` и `reports/metrics/labeling_agreement.json`. Ещё один `run_split()` даёт настоящий `test.jsonl`, равный gold.

Кроме полного процесса есть команда `gold-assisted`. Она собирает gold из частично заполненного листа человека и разметки второго LLM-аннотатора (по умолчанию `data/annotation/claude_labels.jsonl`). Так собран итоговый test: 50 строк проверены вручную, остальные 545 вслепую разметила Claude Opus 5.5 по тем же гайдлайнам. Источник каждой метки виден в полях `label_source` и `annotator`.

```bash
python -m triage.cli gold-assisted --human-sheet data/annotation/human_batch_1_partial.csv --human-rows 50
```

## Команды CLI

| Команда | Функция | Параметры CLI |
| --- | --- | --- |
| `data` | `triage.data.io.run_data` | `--download`, `--force` |
| `eda` | `triage.data.eda.run_eda` | `--n-conversations` (по умолчанию 20000) |
| `sample` | `triage.data.sample.run_sample` | `--force` (пересобрать кеш кандидатов) |
| `label` | `triage.labeling.llm_label.run_label` | `--limit`, `--backend` (только GPU/Colab) |
| `gold-export` | `triage.labeling.gold.run_annotation_export` | `--no-blind` (предзаполнить строки пересечения LLM-метками) |
| `gold-import` | `triage.labeling.gold.run_gold_import` | `--no-strict` |
| `gold-assisted` | `triage.labeling.gold.run_gold_assisted` | `--human-sheet`, `--human-rows`, `--assistant` |
| `split` | `triage.data.split.run_split` | `--final` (test из gold, после `gold-import`) |

У самой функции `run_label` есть ещё параметры `cache_path`, `input_path` и `output_path`.

## Зависимости

Нужны `pandas`, `pyarrow`, `numpy`, `pyyaml`, `scikit-learn` и `huggingface_hub`, все они есть в `requirements.txt`. Для разметки в Colab нужны `torch`, `transformers`, `accelerate` и `bitsandbytes`, они тоже там есть. `vllm` опционален и ставится только в Colab: в requirements его нет, потому что он тянет свой torch. `matplotlib` нужен только ноутбуку 00.

## Решения

Таксономия v1 содержит 16 intent и 57 sub-intent, маппинг со старой версии лежит в `v0_to_v1` в `taxonomy.yaml`. Обоснование — в `docs/eda.md`, §3–4. После silver-разметки sub-intent, у которых меньше 12 примеров, слиты с соседними (`v1_merges` в том же файле), в итоге осталось 47 sub-intent.

Supplemental-файл (8.3k диалогов про отмену) в выборку не вошёл.

Gold — это по одной реплике из 600 разных диалогов. Он стратифицирован (минимум 20 примеров на класс), поэтому распределение классов в нём не естественное. В silver берётся 1–3 реплики на диалог.

Каждый gold-лист рассчитан на 150 строк на человека: 90 своих и 60 пересечений (10 пар × 15 = 150 общих строк). Изначально план был 120 строк, но тогда при 150 пересечениях gold получился бы только из 450 реплик. Чтобы вернуться к 120, нужно уменьшить `gold_candidates` до 450 в `data.yaml` и пересобрать сэмпл.

По умолчанию (`blind_overlap=True`) строки пересечения идут в листы без LLM-меток. С флагом `--no-blind` они предзаполняются, и тогда κ и «LLM vs gold» выходят оптимистичными из-за якорения.

Правила для sentiment, urgency и NER взяты из `docs/guidelines_ner_urgency.md` без изменений, в том числе «любая жалоба на поломку = negative». Для новых intent добавлены уточнения urgency: поломка аксессуара или приложения — medium, спам — medium, взлом — critical, опасение за приватность без инцидента — low. Они есть и в промпте, и в гайдлайнах.

Имена маскируются по шаблонам вроде «my name is X». Имена в обращениях агента («Thank you, Alissa») не маскируются: они синтетические, а для них понадобился бы NER. PIN определяется по ключевым словам в контексте и по ответам вида «it's 1234».
