# Handoff P2: классификация intent / sub-intent

Ветка: `feat/classification`. Владелец модуля: P2 (ML Engineer, Classification).
Документ для того, кто продолжит работу: что готово, как запускать и что делать дальше.

## 1. Что сделано

- **`build_input`**: единый способ превратить реплику клиента и контекст в строку для модели. Им же пользуются P3 (sentiment/urgency) и P4 (запросы в retrieval).
- **Baseline**: TF-IDF (word 1–2 + char_wb 2–5 n-grams) + LogisticRegression или LinearSVC, `class_weight="balanced"`. `C` подбирается по macro-F1 на val, итоговые метрики считаются на test.
- **Transformer-тренер** на HF Trainer: взвешенная cross-entropy, оценка каждую эпоху, early stopping и выбор лучшего чекпойнта по val macro-F1, temperature scaling на val для калибровки уверенности. Сохраняется только лучшая модель. Тренер универсален по `label_field`, поэтому P3 может обучать sentiment и urgency через свои конфиги.
- **Инференс**: `TextClassifier` с одинаковым API для sklearn и HF. `ClassificationModule` выдаёт intent + sub-intent для пайплайна, при этом sub-intent согласован с intent.
- **Анализ**: метрики в формате команды, confusion matrix (PNG), top-ошибки (CSV), per-class отчёт (CSV), ECE, частые путаницы, иерархическая оценка sub-intent, бенчмарк latency (p50/p95).
- **Конфиги** `configs/models/*.yaml`, **Colab-ноутбук** `notebooks/10_p2_intent_training.ipynb`, **фикстура** с 56 примерами и **тесты** (21 тест, работают без torch).
- Baseline прогнан локально на фикстуре: всё работает, предсказание занимает ~2 ms на реплику. Метрики на фикстуре ничего не значат (56 примеров), поэтому в `reports/` их не коммитили.

## 2. Карта файлов

| Файл | Что внутри |
|---|---|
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

## 3. Формат входа модели (`build_input`)

```text
agent: Thanks, I have verified your account. What seems to be the problem?
client: hi
[MSG] my internet has been super slow since monday
```

- Контекст идёт в хронологическом порядке, последние `max_context_turns` реплик. Каждая реплика контекста обрезается до последних 300 символов, потому что в конце реплики агента обычно стоит вопрос, на который отвечает клиент.
- Текущее сообщение стоит **последним** и помечено `[MSG]`. У токенизатора стоит `truncation_side="left"`: если вход длиннее `max_length`, сначала отрезается самый старый контекст, а сообщение клиента остаётся целым.
- При `use_context=True` маркер `[MSG]` ставится даже при пустом контексте, чтобы вход на обучении и на инференсе выглядел одинаково. При `use_context=False` возвращается только нормализованный текст сообщения (так удобно P4 для BM25).
- Специальные токены в словарь не добавляются, обычный текст модель выучивает сама.
- PII не маскируем: это делает P1 при препроцессинге.

## 4. Принятые решения и почему

1. **Transformer: `roberta-base`, а не DeBERTa-v3-base.** Обучение идёт на T4 в fp16. У RoBERTa fp16 стабилен, а у DeBERTa-v3 в fp16 бывают NaN/overflow (bf16 на T4 нет). Ещё важнее CPU-инференс в демо: при цели p95 < 300 ms на весь пайплайн без генерации на CPU запускается несколько моделей (intent, sub-intent, sentiment, urgency, NER). DeBERTa-v3-base примерно в 1.5–2 раза медленнее на CPU и тяжелее (словарь 128k). Разница в качестве на ~4k шумных LLM-метках, скорее всего, меньше шума разметки. DeBERTa оставлена как абляция в ноутбуке (`RUN_DEBERTA = True`).
2. **Sub-intent: плоская модель на метках `intent/sub_intent` (~45 классов) плюс иерархическое ограничение на инференсе.** Отдельные модели «по одной на intent» дают 14 маленьких классификаторов по 200–400 примеров, это сложно в обучении и в демо. Плоская модель обучается за один прогон. На инференсе `sub_intent_from_proba` берёт argmax только среди подклассов **предсказанного** intent и перенормирует вероятности, поэтому sub-intent никогда не противоречит intent. `evaluate_hierarchical` сравнивает три варианта: flat, с ограничением по предсказанному intent и с ограничением по gold intent. Последний вариант даёт верхнюю оценку и показывает, какая доля ошибок sub-intent наследуется от intent. Цифры пригодятся для слайда.
3. **Baseline с контекстом** (`use_context: true`, изменено 08.12 после первых данных). Гипотеза, что слова агента в TF-IDF мешают, не подтвердилась: на val с контекстом intent macro-F1 0.69 против 0.57, sub-intent 0.52 против 0.43. Многие реплики («Okay, got it») понятны только из контекста. Варианты без контекста (`intent_baseline_noctx`, `intent_transformer_noctx`) считаются в ноутбуке как абляции.
4. **Веса классов**: `balanced` (n / (k·n_c)) с обрезкой до 10 и нормировкой к среднему 1. Это соответствует macro-F1 и не даёт редким классам с 3–5 примерами раскачивать обучение. Есть варианты `sqrt` и `none`.
5. **Подбор гиперпараметров только по val.** На test (gold) ничего не подбирается: `C` у baseline выбирается по val, early stopping и temperature тоже по val.
6. **Уверенность.** У LogReg это `predict_proba`. У LinearSVC это softmax от margin, то есть псевдо-уверенность: значения низкие, порогом её не использовать. У transformer это softmax(logits / T), где T подобран на val (temperature scaling). В отчёте есть ECE.
7. **Метки, которых нет в train**, модель предсказать не может. Они перечислены в `metrics.unseen_labels` и снижают macro-F1. Macro-F1 считается по объединению gold и предсказанных меток (как sklearn по умолчанию).
8. **Основной split отчёта: `test`.** Если test ещё пуст, используется `val`. Метрики val всегда лежат в `val_metrics`.

## 5. Как запускать локально (CPU, только baseline)

```bash
cd <репозиторий>
# тесты
PYTHONPATH=src python -m pytest -p no:cacheprovider tests/test_classification_*.py
# baseline на реальных данных (когда P1 положит data/processed/*.jsonl)
PYTHONPATH=src python -c "from triage.classification.commands import run_train_baseline, run_summary; run_train_baseline(); run_summary()"
# baseline на фикстуре (быстрая проверка; отчёты положить во временную папку, не коммитить)
PYTHONPATH=src python -c "from triage.classification.commands import run_train_baseline; run_train_baseline(['models/intent_baseline'], overrides={'data_path': 'tests/fixtures/classification_sample.jsonl', 'output_dir': 'models/tmp', 'metrics_path': 'reports/tmp/intent.json', 'errors_dir': 'reports/tmp', 'figures_dir': 'reports/tmp'})"
```

На Windows (PowerShell): `$env:PYTHONPATH="src"; python -m pytest ...`. Когда интегратор подключит хуки к CLI: `python -m triage.cli train-baseline`.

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

## 6. Что запускать в Colab (по шагам)

Ноутбук: `notebooks/10_p2_intent_training.ipynb`.

1. Открыть ноутбук в Colab (File → Open notebook → GitHub → `andr3w13/telecom-ticket-triage`, ветка `feat/classification` или `main` после слияния).
2. Runtime → Change runtime type → **T4 GPU**.
3. В ячейке настроек задать `BRANCH`. Если данных P1 ещё нет в выбранной ветке, поставить `USE_FIXTURE = True`. Получится smoke-test за 2–3 минуты, он только проверяет, что код работает.
4. (Опционально) Secrets → `HF_TOKEN`. Для `roberta-base` токен не нужен, он нужен только для `PUSH_TO_HUB`.
5. Runtime → Run all. Colab попросит доступ к Google Drive, его нужно разрешить.
6. Время на полных данных: baseline 1–3 мин, каждый transformer 5–15 мин, абляции ещё 10–15 мин, DeBERTa (если включена) ещё ~15 мин.
7. В конце скачается `reports_p2.zip` (копия лежит в `MyDrive/telecom-triage/reports_p2.zip`).

### Что получится на выходе и куда положить

| Что | Где | Что сделать |
|---|---|---|
| Модели (`meta.json`, `model.joblib` или HF-веса + токенизатор) | `MyDrive/telecom-triage/models/<name>/` | в git **не класть**; дать ссылку в README; для демо скопировать в `models/<name>/` |
| Метрики | `reports/metrics/{intent,sub_intent}_{baseline,baseline_svm,transformer}.json`, `intent_baseline_noctx.json`, `intent_transformer_noctx.json`, (`intent_deberta.json`) | распаковать zip в корень репозитория и закоммитить |
| Иерархия sub-intent | `reports/metrics/sub_intent_hierarchy_transformer.json` | закоммитить |
| Latency | `reports/metrics/latency_<name>.json` (p50/p95 на CPU Colab, 2 vCPU) | закоммитить, перепроверить на ноутбуке для демо |
| Confusion matrix | `reports/figures/cm_<name>.png` | закоммитить, лучшие взять в презентацию |
| Ошибки | `reports/errors/<name>_errors.csv` (самые уверенные ошибки первыми), `<name>_per_class.csv` | закоммитить; в `error_category` вручную разметить 30+ ошибок |

Ориентиры (CLAUDE.md): intent baseline macro-F1 ≥ 0.70, transformer ≥ 0.85, sub-intent ≥ 0.70, latency p95 < 300 ms на весь пайплайн без генерации.

## 7. Зависимости

Уже есть в `requirements.txt`: `scikit-learn`, `numpy`, `pandas`, `pyyaml`, `torch`, `transformers`, `accelerate` (нужен HF Trainer).
**Добавить:** `matplotlib` (картинка confusion matrix; без него анализ работает, только PNG не создаётся) и `joblib` (ставится вместе со scikit-learn, но лучше зафиксировать явно). Для абляции с DeBERTa нужны `sentencepiece` и `protobuf`, в Colab они есть.
Код transformer-тренера локально **не запускался** (torch нет в venv, тяжёлое считается только в Colab). Он рассчитан на `transformers` ≥ 4.41 (`eval_strategy`), для старых версий есть fallback на `evaluation_strategy`. В `Trainer` не передаётся `tokenizer=`, так что код должен работать и с transformers 5. Первый прогон стоит сделать с `USE_FIXTURE = True`, чтобы быстро поймать несовместимости.

## 8. CLI-хуки (для интегратора, `src/triage/cli.py`)

Все в `triage.classification.commands`, у всех есть опциональные `config_names` и `overrides`:

| Команда CLI | Функция | Где запускать |
|---|---|---|
| `train-baseline` | `run_train_baseline()` (4 конфига baseline) | локально / CPU |
| `train-intent` | `run_train_intent()` (intent + sub-intent transformer) | Colab GPU |
| `analyze-classification` (новая) | `run_error_analysis(split="test")` | где лежат модели |
| `eval-classification-hierarchy` (новая, необязательно) | `run_eval_hierarchy()` | где лежат модели |
| `bench-classification` (новая) | `run_benchmark_latency(device="cpu")` | где лежат модели |
| часть `eval-all` | `run_summary()` (таблица по `reports/metrics/*.json`) | везде |

Пайплайн (P1): в `TriagePipeline.__init__` сделать `ClassificationModule.load(load_config("models/classification"))` в `try/except FileNotFoundError`, при ошибке оставить заглушку. В `run`: `out = self.clf.predict(text, context)`, затем `Prediction(**out["intent"])`, `Prediction(**out["sub_intent"])`.

## 9. Открытые вопросы и предложения

1. **`.gitignore` игнорирует `configs/models/`.** Правило `models/` срабатывает на любую папку с таким именем. Мои конфиги добавлены через `git add -f`, поэтому они отслеживаются, но **новые** файлы в `configs/models/` (например, конфиги P3) git молча проигнорирует. Предлагаю заменить `models/` на `/models/` (P1).
2. Таксономия v1 может поменяться после EDA. Код от этого не зависит, список меток берётся из train. Нужно только перепроверить, что имена sub-intent уникальны внутри intent: плоская метка `intent/sub_intent` это гарантирует в любом случае.
3. Редкие sub-intent (< 5 примеров в train) дадут шумный macro-F1. Варианты: P1 досэмплирует их или они объединяются в `<intent>/other` в таксономии v1. Это решение тимлида.
4. Порог уверенности для отказа (`intent = other` с низкой уверенностью, CLAUDE.md, раздел 6) задаётся в P5/пайплайне. Для transformer уверенность откалибрована (temperature), для LinearSVC порогом пользоваться нельзя.
5. Контракт не меняю. Предложение: в `TriageResult.sub_intent` полезно было бы хранить и полную метку `intent/sub_intent`, но это не обязательно.

## 10. Следующие шаги для того, кто продолжит

1. После CP1 (данные от P1) прогнать ноутбук целиком на T4, закоммитить `reports/` и дать ссылку на модели на Drive/HF Hub.
2. Error analysis для презентации: в `reports/errors/intent_transformer_errors.csv` разметить колонку `error_category` минимум у 30 ошибок (например: шум LLM-метки / пограничный класс / нужен контекст / несколько тем в одной реплике / опечатки) и посчитать доли.
3. Сравнить baseline и transformer, контекст и без него, DeBERTa и RoBERTa. Взять `run_summary()` и `sub_intent_hierarchy_*.json` в таблицу результатов.
4. Если latency transformer на CPU слишком большая: уменьшить `max_length` до 128, попробовать `distilroberta-base` (поменять `model_name` в конфиге) или динамическую int8-квантизацию (`torch.quantization.quantize_dynamic`), либо ONNX.
5. Посмотреть per-class отчёт: если какой-то класс стабильно путается (например, `billing` и `payment`), обсудить с P1 правку гайдлайнов разметки.
