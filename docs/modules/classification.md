# Классификация intent и sub-intent

Код лежит в `src/triage/classification/`. Модуль обучает и запускает классификаторы темы обращения: baseline на TF-IDF и transformer на `roberta-base`.

## Что умеет модуль

Функция `build_input` превращает реплику клиента и контекст в одну строку для модели. Ею же пользуются модели sentiment и urgency, а также retrieval при построении запросов.

Baseline — это TF-IDF (word 1–2 и char_wb 2–5 n-grams) плюс LogisticRegression или LinearSVC с `class_weight="balanced"`. `C` подбирается по macro-F1 на val, итоговые метрики считаются на test. Предсказание baseline занимает ~2 ms на реплику.

Transformer обучается на HF Trainer: взвешенная cross-entropy, оценка каждую эпоху, early stopping и выбор лучшего чекпойнта по val macro-F1, temperature scaling на val для калибровки уверенности. Сохраняется только лучшая модель. Тренер не привязан к конкретной задаче, поле с меткой задаётся через `label_field`, поэтому на нём же обучаются sentiment и urgency (см. [ner_attributes.md](ner_attributes.md)).

Для инференса есть `TextClassifier` с одинаковым API для sklearn и HF. `ClassificationModule` выдаёт пайплайну intent и sub-intent, причём sub-intent всегда согласован с intent.

Анализ считает метрики, строит confusion matrix (PNG), выгружает top-ошибки и per-class отчёт в CSV, считает ECE, частые путаницы, иерархическую оценку sub-intent и latency (p50/p95).

Конфиги лежат в `configs/models/*.yaml`, обучение идёт в Colab-ноутбуке `notebooks/10_p2_intent_training.ipynb`. Для тестов есть фикстура с 56 примерами и 21 тест, которые работают без torch.

## Карта файлов

| Файл | Что внутри |
| --- | --- |
| `src/triage/classification/features.py` | `build_input(text, context, use_context=True, max_context_turns=3, max_turn_chars=300)` |
| `src/triage/classification/data.py` | загрузка `data/processed/{train,val,test}.jsonl` (или одного файла с полем `split`), метки (в том числе плоские `intent/sub_intent`) |
| `src/triage/classification/train.py` | `train_baseline(cfg)`, `train_transformer(cfg)`, `train_from_config(cfg)`, общая оценка и запись отчёта |
| `src/triage/classification/hf_trainer.py` | обучение на HF Trainer (torch импортируется только здесь, модуль загружается лениво) |
| `src/triage/classification/predictor.py` | `TextClassifier`, `sub_intent_from_proba`, `ClassificationModule` |
| `src/triage/classification/evaluate.py` | метрики, ECE, JSON-отчёт, confusion matrix PNG, CSV ошибок и per-class, сводная таблица |
| `src/triage/classification/analysis.py` | повторный анализ ошибок сохранённой модели, `evaluate_hierarchical`, `benchmark_latency` |
| `src/triage/classification/commands.py` | CLI-хуки `run_*` |
| `configs/models/intent_baseline.yaml`, `intent_baseline_svm.yaml` | baseline intent (LogReg / SVM) |
| `configs/models/sub_intent_baseline.yaml`, `sub_intent_baseline_svm.yaml` | baseline sub-intent |
| `configs/models/intent_transformer.yaml`, `sub_intent_transformer.yaml` | roberta-base |
| `configs/models/classification.yaml` | пути к моделям для пайплайна (`ClassificationModule.load`) |
| `notebooks/10_p2_intent_training.ipynb` | Colab: обучение, абляции, анализ, latency, выгрузка отчётов |
| `tests/fixtures/classification_sample.jsonl` | 56 вручную написанных примеров (14 intent × 4: 2 train / 1 val / 1 test) |
| `tests/test_classification_features.py`, `tests/test_classification_baseline.py` | тесты |

## Формат входа модели

```text
agent: Thanks, I have verified your account. What seems to be the problem?
client: hi
[MSG] my internet has been super slow since monday
```

Контекст идёт в хронологическом порядке, берутся последние `max_context_turns` реплик. Каждая реплика контекста обрезается до последних 300 символов: в конце реплики агента обычно стоит вопрос, на который и отвечает клиент.

Текущее сообщение стоит последним и помечено `[MSG]`. У токенизатора выставлен `truncation_side="left"`, так что если вход длиннее `max_length`, первым отрезается самый старый контекст, а сообщение клиента остаётся целым.

При `use_context=True` маркер `[MSG]` ставится даже при пустом контексте, чтобы вход на обучении и на инференсе выглядел одинаково. При `use_context=False` возвращается только нормализованный текст сообщения, это удобно для BM25 в retrieval. Специальные токены в словарь не добавляются, обычный текст модель выучивает сама. PII внутри `build_input` не маскируется: это происходит раньше, при препроцессинге данных и в пайплайне перед инференсом.

## Решения

Для transformer выбран `roberta-base`, DeBERTa-v3-base осталась абляцией. Обучение идёт на T4 в fp16. У RoBERTa fp16 стабилен, у DeBERTa-v3 в fp16 бывают NaN/overflow, а bf16 на T4 нет. Ещё важнее CPU-инференс в демо: цель p95 < 300 ms на весь пайплайн без генерации, а на CPU при этом крутится несколько моделей (intent, sub-intent, sentiment, urgency, NER). DeBERTa-v3-base примерно в 1.5–2 раза медленнее на CPU и тяжелее (словарь 128k). Разница в качестве на ~4k шумных LLM-метках, скорее всего, меньше шума самой разметки. В ноутбуке DeBERTa включается флагом `RUN_DEBERTA = True`.

Sub-intent предсказывает одна плоская модель на метках `intent/sub_intent` (~45 классов), а на инференсе к ней добавляется иерархическое ограничение. Отдельные модели «по одной на intent» дали бы 14 маленьких классификаторов по 200–400 примеров, с ними сложно и в обучении, и в демо. Плоская модель обучается за один прогон. На инференсе `sub_intent_from_proba` берёт argmax только среди подклассов предсказанного intent и перенормирует вероятности, поэтому sub-intent никогда не противоречит intent. `evaluate_hierarchical` сравнивает три варианта: flat, с ограничением по предсказанному intent и с ограничением по gold intent. Последний даёт верхнюю оценку и показывает, какая доля ошибок sub-intent досталась от intent.

Baseline использует контекст (`use_context: true`). Была гипотеза, что слова агента в TF-IDF мешают, но она не подтвердилась: на val с контекстом intent macro-F1 0.69 против 0.57, sub-intent 0.52 против 0.43. Многие реплики («Okay, got it») понятны только из контекста. Варианты без контекста (`intent_baseline_noctx`, `intent_transformer_noctx`) считаются в ноутбуке как абляции.

Веса классов — `balanced` (n / (k·n_c)) с обрезкой до 10 и нормировкой к среднему 1. Это согласуется с macro-F1 и не даёт редким классам с 3–5 примерами раскачивать обучение. Есть ещё варианты `sqrt` и `none`.

Гиперпараметры подбираются только по val. На test (gold) ничего не подбирается: `C` у baseline, early stopping и temperature берутся по val.

Уверенность у LogReg — это `predict_proba`. У LinearSVC это softmax от margin, то есть псевдо-уверенность с низкими значениями, и порогом её использовать нельзя. У transformer это softmax(logits / T), где T подобрана на val (temperature scaling). ECE есть в отчёте.

Метки, которых нет в train, модель предсказать не может. Они перечислены в `metrics.unseen_labels` и снижают macro-F1. Macro-F1 считается по объединению gold и предсказанных меток, как sklearn по умолчанию.

Основной split отчёта — `test`. Если test пуст, используется `val`. Метрики val всегда лежат в `val_metrics`.

## Результаты на test

Test — 595 реплик (50 проверены человеком, 545 размечены Claude Opus 5.5), macro-F1 из `reports/metrics/classification_test.json`:

| Модель | intent | sub-intent |
| --- | --- | --- |
| TF-IDF + LogReg | 0.6209 | 0.4849 |
| TF-IDF + LinearSVC | 0.6153 | 0.4733 |
| RoBERTa-base | 0.6838 | 0.5156 |

## Локальный запуск (CPU, только baseline)

```bash
cd <репозиторий>
# тесты
PYTHONPATH=src python -m pytest -p no:cacheprovider tests/test_classification_*.py
# baseline на реальных данных (data/processed/*.jsonl)
PYTHONPATH=src python -c "from triage.classification.commands import run_train_baseline, run_summary; run_train_baseline(); run_summary()"
# baseline на фикстуре (быстрая проверка; отчёты во временную папку, не коммитить)
PYTHONPATH=src python -c "from triage.classification.commands import run_train_baseline; run_train_baseline(['models/intent_baseline'], overrides={'data_path': 'tests/fixtures/classification_sample.jsonl', 'output_dir': 'models/tmp', 'metrics_path': 'reports/tmp/intent.json', 'errors_dir': 'reports/tmp', 'figures_dir': 'reports/tmp'})"
```

На Windows (PowerShell) переменная задаётся так: `$env:PYTHONPATH="src"; python -m pytest ...`. Через CLI baseline обучается командой `python -m triage.cli train-baseline`.

Использование обученной модели:

```python
from triage.classification import TextClassifier, ClassificationModule
clf = TextClassifier.load("models/intent_baseline")
clf.predict("my internet is slow", context=[{"speaker": "agent", "text": "How can I help?"}])
# {"label": "mobile_data", "confidence": 0.71}

from triage.utils import load_config
module = ClassificationModule.load(load_config("models/classification"))
module.predict("my internet is slow")
# {"intent": {"label": ..., "confidence": ...}, "sub_intent": {"label": "slow_speed", "confidence": ...}}
```

Пайплайн загружает модуль так же, через `ClassificationModule.load(load_config("models/classification"))`. Если моделей нет, пайплайн не падает и переключается на заглушку.

## Обучение в Colab

Ноутбук `notebooks/10_p2_intent_training.ipynb` открывается в Colab через File → Open notebook → GitHub → `andr3w13/telecom-ticket-triage`. Runtime нужен с **T4 GPU** (Runtime → Change runtime type). В ячейке настроек задаётся `BRANCH`. Флаг `USE_FIXTURE = True` запускает smoke-test на фикстуре за 2–3 минуты, он только проверяет, что код работает. Секрет `HF_TOKEN` для `roberta-base` не нужен, он нужен только для `PUSH_TO_HUB`. Дальше Runtime → Run all, Colab попросит доступ к Google Drive.

На полных данных baseline обучается 1–3 мин, каждый transformer 5–15 мин, абляции добавляют ещё 10–15 мин, DeBERTa (если включена) ещё ~15 мин. В конце скачивается `reports_p2.zip`, копия лежит в `MyDrive/telecom-triage/reports_p2.zip`.

| Что | Где | Примечание |
| --- | --- | --- |
| Модели (`meta.json`, `model.joblib` или HF-веса + токенизатор) | `MyDrive/telecom-triage/models/<name>/` | в git не кладутся; для демо копируются в `models/<name>/` |
| Метрики | `reports/metrics/{intent,sub_intent}_{baseline,baseline_svm,transformer}.json`, `intent_baseline_noctx.json`, `intent_transformer_noctx.json`, (`intent_deberta.json`) | распаковать zip в корень репозитория |
| Иерархия sub-intent | `reports/metrics/sub_intent_hierarchy_transformer.json` | |
| Latency | `reports/metrics/latency_<name>.json` (p50/p95 на CPU Colab, 2 vCPU) | на машине для демо цифры будут другими |
| Confusion matrix | `reports/figures/cm_<name>.png` | |
| Ошибки | `reports/errors/<name>_errors.csv` (самые уверенные ошибки первыми), `<name>_per_class.csv` | в колонке `error_category` ошибки размечаются вручную |

Ориентиры по качеству: intent baseline macro-F1 ≥ 0.70, transformer ≥ 0.85, sub-intent ≥ 0.70, latency p95 < 300 ms на весь пайплайн без генерации.

## Зависимости

Нужны `scikit-learn`, `numpy`, `pandas`, `pyyaml`, `torch`, `transformers` и `accelerate` (его требует HF Trainer). `matplotlib` рисует confusion matrix: без него анализ работает, только PNG не создаётся. `joblib` ставится вместе со scikit-learn, но в `requirements.txt` зафиксирован явно. Для абляции с DeBERTa нужны `sentencepiece` и `protobuf`, в Colab они есть.

Тренер рассчитан на `transformers` ≥ 4.41 (`eval_strategy`), для старых версий есть fallback на `evaluation_strategy`. В `Trainer` не передаётся `tokenizer=`, поэтому код работает и с transformers 5. Несовместимости быстрее всего ловить первым прогоном с `USE_FIXTURE = True`.

## Команды

Все функции лежат в `triage.classification.commands`, у всех есть опциональные `config_names` и `overrides`.

| Команда CLI | Функция | Где запускать |
| --- | --- | --- |
| `train-baseline` | `run_train_baseline()` (4 конфига baseline) | локально / CPU |
| `train-intent` | `run_train_intent()` (intent + sub-intent transformer) | Colab GPU |
| `error-analysis` | `run_error_analysis(split="test")` | там, где лежат модели |
| `eval-all` | `run_summary()` (таблица по `reports/metrics/*.json`) | везде |
| — | `run_eval_hierarchy()` | там, где лежат модели |
| — | `run_benchmark_latency(device="cpu")` | там, где лежат модели |

## Ограничения

Таксономия на код не влияет: список меток берётся из train. Плоская метка `intent/sub_intent` гарантирует уникальность имён sub-intent даже при совпадении названий в разных intent.

Редкие sub-intent (< 5 примеров в train) дают шумный macro-F1.

Порог уверенности для отказа (intent = `other` с низкой уверенностью) задаётся в генерации и пайплайне. У transformer уверенность откалибрована через temperature, у LinearSVC порогом пользоваться нельзя.

Если latency transformer на CPU слишком большая, можно уменьшить `max_length` до 128, взять `distilroberta-base` (поменять `model_name` в конфиге), включить динамическую int8-квантизацию (`torch.quantization.quantize_dynamic`) или перейти на ONNX.
