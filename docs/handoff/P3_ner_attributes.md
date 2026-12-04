# Handoff P3: NER + sentiment/urgency + маршрутизация

Ветка: `feat/ner-attributes`. Документ для человека, который продолжит работу над модулем P3.

## 1. Что сделано

| Задача | Статус | Где |
|---|---|---|
| Конвертация char-спанов в BIO и обратно, выравнивание на сабворды, seqeval strict | готово, покрыто тестами | `src/triage/ner/bio.py`, `src/triage/ner/metrics.py` |
| Rule-baseline NER (regex + газеттиры), газеттиры дополнены по реальному корпусу | готово | `src/triage/ner/rules.py`, `configs/ner_gazetteers.yaml` |
| NER на transformer (HF Trainer, token classification) + инференс | код готов, **нужно обучить в Colab** | `src/triage/ner/train.py`, `src/triage/ner/model.py`, `configs/models/ner.yaml` |
| GLiNER zero-shot для сравнения | код готов, запуск в Colab | `src/triage/ner/model.py` (`GlinerNER`) |
| Фасад `NERTagger` (rules / model / gliner, fallback на rules) | готово | `src/triage/ner/tagger.py` |
| Sentiment/urgency: TF-IDF + LogReg baseline | готово, обучается локально за секунды | `src/triage/attributes/baseline.py`, `train.py` |
| Sentiment/urgency на transformer | конфиги готовы, обучение через тренер P2 в Colab | `configs/models/{sentiment,urgency}_transformer.yaml` |
| Правила-сигналы urgency (кража, мошенничество, полная потеря связи, экстренный случай, повторное обращение, крупная сумма) с флагом вкл/выкл и абляцией | готово | `src/triage/attributes/rules.py`, `configs/attribute_rules.yaml` |
| `AttributesPredictor` (rules / tfidf / transformer, fallback на rules) | готово | `src/triage/attributes/predictor.py` |
| Маршрутизация: минимум по интенту, critical → L2, negative + high → приоритет выше | готово, тесты | `src/triage/routing.py`, `configs/routing.yaml` |
| Гайдлайны NER/urgency/sentiment | готово | `docs/guidelines_ner_urgency.md` |
| Colab-ноутбук | готово, валиден, не запускался (нет GPU и данных) | `notebooks/20_p3_ner_attributes.ipynb` |
| Тесты (53 шт., без torch) | проходят | `tests/test_ner_*.py`, `tests/test_attributes.py`, `tests/test_routing.py` |

## 2. Карта файлов

```
configs/
  ner_gazetteers.yaml            # словари и regex для rule-NER (редактируется без кода)
  attribute_rules.yaml           # сигналы urgency + fallback-словари sentiment/urgency
  routing.yaml                   # очереди, приоритеты/SLA, правила эскалации
  models/ner.yaml                # NERTagger.load(cfg) + гиперпараметры обучения NER
  models/attributes.yaml         # AttributesPredictor.load(cfg) + TF-IDF baseline
  models/sentiment_transformer.yaml  # схема конфига P2 (train_transformer)
  models/urgency_transformer.yaml    # схема конфига P2
src/triage/ner/
  bio.py        # tokenize_words, spans_to_bio, bio_to_spans, align_labels_with_tokens
  metrics.py    # evaluate_spans / seqeval_report (strict, IOB2, по типам)
  rules.py      # RuleNER
  model.py      # TransformerNER, GlinerNER (torch/gliner импортируются лениво)
  tagger.py     # NERTagger — публичный API
  train.py      # train_ner, run_train_ner, run_eval_ner
  data.py       # load_split, read_jsonl, write_metrics, git_commit (общие хелперы P3)
src/triage/attributes/
  rules.py      # UrgencyRules (сигналы), RuleSentiment, RuleUrgency (fallback)
  baseline.py   # TfidfAttributeModel, format_input
  predictor.py  # AttributesPredictor — публичный API
  train.py      # train_tfidf_baselines, run_train_attributes, run_attributes_ablation
src/triage/routing.py
docs/guidelines_ner_urgency.md
notebooks/20_p3_ner_attributes.ipynb
tests/fixtures/ner_attributes_sample.jsonl   # 54 реплики, размечены вручную
tests/test_ner_bio.py, test_ner_rules.py, test_ner_attributes_e2e.py, test_attributes.py, test_routing.py
```

## 3. Как пользоваться из кода

```python
from triage.utils import load_config
from triage.ner import NERTagger
from triage.attributes import AttributesPredictor
from triage.routing import Router

ner = NERTagger.load(load_config("models/ner"))                 # backend из конфига
attrs = AttributesPredictor.load(load_config("models/attributes"))
router = Router()

text = "my phone was stolen yesterday in Chicago, block my SIM card right away!"
entities = ner.predict(text)                 # list[Entity] с настоящими start/end
a = attrs.predict(text, context=None)
# {"sentiment": {"label", "confidence"}, "urgency": {"label", "confidence"},
#  "urgency_signals": ["theft_or_loss", "urgent_request"]}
route, reasons = router.route_with_reasons(
    intent="lost_stolen", urgency=a["urgency"]["label"],
    sentiment=a["sentiment"]["label"], sentiment_confidence=a["sentiment"]["confidence"])
```

**Для P1 (интеграция в `pipeline.py`):**
- передавать в `router.route(...)` ещё и `sentiment=` и `sentiment_confidence=` (сигнатура `route(intent, urgency)` не сломана, это необязательные kwargs);
- для показа в UI urgency лучше прогнать через `router.adjust_urgency(intent, urgency)`: для `lost_stolen` поднимется до `critical`, и показанная срочность совпадёт с маршрутом;
- `AttributesPredictor.predict` возвращает лишний ключ `urgency_signals`. В `TriageResult` его класть некуда, но его можно показать в UI как объяснение.

Если весов нет (свежий клон), оба модуля сами переключаются на правила и пишут warning. Демо не падает.

## 4. Локальный запуск (CPU, без torch)

```bash
cd <repo>
# тесты
PYTHONPATH=src python -m pytest -p no:cacheprovider tests/test_ner_bio.py tests/test_ner_rules.py \
    tests/test_ner_attributes_e2e.py tests/test_attributes.py tests/test_routing.py

# rule-NER на фикстуре (метрики в консоль)
PYTHONPATH=src python -c "from triage.ner.train import run_eval_ner; \
print(run_eval_ner(backend='rules', data_path='tests/fixtures/ner_attributes_sample.jsonl', write=False)['f1'])"

# после появления data/processed/*.jsonl (ветка P1):
PYTHONPATH=src python -c "from triage.ner.train import run_eval_ner; run_eval_ner(backend='rules')"
#   -> reports/metrics/ner_rules.json
PYTHONPATH=src python -c "from triage.attributes.train import run_train_attributes; run_train_attributes('tfidf')"
#   -> models/attributes/{sentiment,urgency}_tfidf_logreg/ + reports/metrics/{sentiment,urgency}_tfidf_logreg.json
```

Локально на фикстуре (цифры **завышены**: фикстуру и правила писал один человек, фикстура маленькая):
- rule-NER: entity F1 ≈ 0.99;
- rules-fallback sentiment macro-F1 ≈ 0.94, urgency ≈ 0.83;
- TF-IDF на 34 train-примерах ничего не значит, это только проверка, что код работает.

Реальные цифры появятся только на gold test.

## 5. Colab по шагам

Ноутбук: `notebooks/20_p3_ner_attributes.ipynb`.

1. Дождаться слияния веток P1 (данные `data/processed/*.jsonl`) и P2 (`triage.classification`) в `main`. До слияния можно поставить `BRANCH = "feat/ner-attributes"`, но тогда в ветке не будет данных.
2. Открыть ноутбук в Colab (File → Open notebook → GitHub), Runtime → **T4 GPU**.
3. В секретах Colab добавить `HF_TOKEN`.
4. Run all. Ячейки идут по порядку:
   - §1 статистика данных;
   - §2.1 rule-NER → `reports/metrics/ner_rules.json`;
   - §2.2 roberta-base NER (~10–15 мин) → `models/ner/roberta-base`, `reports/metrics/ner_roberta-base.json`;
   - §2.2 опционально deberta-v3-base (`RUN_DEBERTA = True`);
   - §2.3 GLiNER zero-shot → `reports/metrics/ner_gliner.json`;
   - §3 TF-IDF sentiment/urgency → `reports/metrics/{sentiment,urgency}_tfidf_logreg.json`;
   - §4 transformer через тренер P2 → `reports/metrics/{sentiment,urgency}_transformer.json` (пути задаёт конфиг, файл пишет тренер P2);
   - §5 абляция urgency-правил на val и test → `reports/metrics/urgency_<backend>_rules_ablation.json`;
   - §6 latency на CPU → `reports/metrics/latency_p3_cpu.json`;
   - §7 копия на Drive (`MyDrive/telecom-triage/p3/`) и скачивание `p3_reports.zip`.
5. Вернуть результаты:
   - распаковать `p3_reports.zip` в `reports/` и закоммитить json;
   - веса оставить на Drive, ссылку дать P1 для README;
   - для демо скопировать `models/ner/roberta-base` и `models/{sentiment,urgency}_transformer` в локальный `models/` и переключить конфиги (см. ниже).

**Переключение демо на обученные модели:**
- `configs/models/ner.yaml`: `backend: model` (путь `model_dir: models/ner/roberta-base` уже стоит);
- `configs/models/attributes.yaml`: в обеих головах `backend: transformer` и `model_dir: models/sentiment_transformer` / `models/urgency_transformer`;
- флаг `urgency_rules.enabled` поставить по результату абляции **на val**.

**Ожидания (гипотезы, не обещания):** NER transformer ≥ 0.75 F1 (цель из CLAUDE.md), rules заметно ниже на реальных данных (≈ 0.5–0.65: словари не покрывают перефразы и опечатки), GLiNER zero-shot ≈ 0.3–0.5 (наши границы спанов и типы специфичны). Sentiment/urgency transformer ≥ 0.75 macro-F1; на urgency правила должны помогать прежде всего классу `critical`.

## 6. Зависимости

Всё уже есть в `requirements.txt`: `scikit-learn` (+ `joblib`), `seqeval`, `pyyaml`, `numpy`, `pandas`, `transformers`, `torch`, `accelerate` (нужен HF Trainer).
Опционально: `gliner`. Ставится только в Colab (`pip install gliner` в ноутбуке), в `requirements.txt` не добавлял.

## 7. CLI-хуки (для P1, в `cli.py`)

| Команда | Вызов |
|---|---|
| `train-ner` | `from triage.ner.train import run_train_ner; run_train_ner()` (GPU) |
| `eval-ner` *(новая, предложение)* | `from triage.ner.train import run_eval_ner; run_eval_ner(backend="rules" \| "model" \| "gliner")` |
| `train-attributes` | `from triage.attributes.train import run_train_attributes; run_train_attributes(model="tfidf")`; с флагом `--model transformer` → `run_train_attributes("transformer")` (GPU, тренер P2) |
| `eval-attributes` *(новая, предложение)* | `from triage.attributes.train import run_attributes_ablation; run_attributes_ablation(split="val")` |

## 8. Принятые решения

- **Единая токенизация по словам** (`tokenize_words`) для обучения, инференса и оценки. Модель учится на словах (`is_split_into_words=True`), метка только на первом сабворде. Все бэкенды оцениваются одинаково: char-спаны → BIO по словам → seqeval strict.
- **roberta-base для NER**, а не deberta-v3-base: на CPU быстрее (бюджет p95 < 300 ms на всё без генерации), byte-level BPE лучше переносит опечатки, нет проблем с fp16 на T4. deberta включается одной строкой в ноутбуке для сравнения.
- **Декодирование BIO мягкое:** `I-X` без `B-X` начинает новую сущность. Метрика считается по исправленному выходу, то есть по тому, что реально получит пайплайн.
- **TF-IDF baseline свой** (sklearn), чтобы не ждать P2. Transformer — только через тренер P2, свой не писал.
- **Контекст:** sentiment без контекста (эмоция в самой реплике), urgency с контекстом из 3 реплик («уже звонил», «всё ещё не работает»).
- **Правила urgency только повышают** (`mode: raise`), понизить уровень модели они не могут.
- **Sentiment:** любая жалоба на неработающую услугу считается `negative`. Поэтому повышение приоритета «negative + high» срабатывает только при уверенности ≥ 0.8.
- **critical → L2-очередь** (`L1_network` → `L2_network`): в CLAUDE.md для отказа и эскалации упоминается L2.
- Хелперы `load_split` / `write_metrics` лежат в `triage/ner/data.py`. Их стоит перенести в `triage.utils` или `triage.data`, когда P1 сделает свои.

## 9. Открытые вопросы и предложения по контрактам (сам не менял)

1. **`.gitignore`:** правило `models/` игнорировало и `configs/models/`. В `main` уже исправлено на `/models/`. В этой ветке конфиги добавлены через `git add -f`.
2. **`TriageResult`:** предлагаю необязательное поле с объяснением маршрута и срочности (`route_reasons: list[str]`, `urgency_signals: list[str]`). Для демо и защиты это наглядно. Сейчас эти данные возвращаются, но в контракт не попадают.
3. **Пример `entities` в CLAUDE.md** содержит `start: 0, end: 0`. Модули P3 отдают настоящие offsets.
4. **Гайдлайны sentiment** формально у P1. Мой вариант (жалоба = negative) описан в `docs/guidelines_ner_urgency.md`, §5. Его нужно согласовать с P1 до LLM-разметки, иначе silver и gold разойдутся.
5. **Офсеты в LLM-разметке:** предлагаю, чтобы LLM возвращала только `{"text", "label"}`, а `start/end` считал код по точной подстроке (подсказка для промпта — `docs/guidelines_ner_urgency.md`, §6).
6. Схема конфига P2 для `train_transformer` принята по описанию интегратора. Если у P2 названия полей отличаются, поправить `configs/models/{sentiment,urgency}_transformer.yaml`.

## 10. Следующие шаги для человека

1. Согласовать с P1 гайдлайны sentiment/urgency/NER до запуска LLM-разметки.
2. После появления `data/processed/*.jsonl`: локально `run_eval_ner(backend="rules")` и `run_train_attributes("tfidf")`, посмотреть ошибки rule-NER на val и дополнить `configs/ner_gazetteers.yaml`. **На test не подбирать.**
3. Запустить ноутбук 20 в Colab, закоммитить метрики, переключить конфиги демо на обученные модели.
4. Error analysis для слайдов: confusion matrix urgency (она лежит в json), 30+ ошибок NER по категориям (границы спана, путаница типов, пропуски), какие сигналы urgency чаще ломают, а какие чинят.
5. Если NER-модель на CPU не укладывается в latency: `max_length: 128`, `torch.set_num_threads`, или distilroberta-base (поменять `model_name` и `model_dir`).
