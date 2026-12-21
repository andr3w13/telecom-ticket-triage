# NER, тональность и срочность

Сюда входят три части пайплайна: извлечение сущностей (`src/triage/ner/`), sentiment и urgency (`src/triage/attributes/`) и маршрутизация (`src/triage/routing.py`).

## Состав модуля

| Задача | Где |
| --- | --- |
| Конвертация char-спанов в BIO и обратно, выравнивание на сабворды, seqeval strict | `src/triage/ner/bio.py`, `src/triage/ner/metrics.py` |
| Rule-baseline NER (regex + газеттиры), газеттиры дополнены по реальному корпусу | `src/triage/ner/rules.py`, `configs/ner_gazetteers.yaml` |
| NER на transformer (HF Trainer, token classification) + инференс | `src/triage/ner/train.py`, `src/triage/ner/model.py`, `configs/models/ner.yaml` |
| GLiNER zero-shot для сравнения (запуск в Colab) | `src/triage/ner/model.py` (`GlinerNER`) |
| Фасад `NERTagger` (rules / model / gliner, fallback на rules) | `src/triage/ner/tagger.py` |
| Sentiment/urgency: TF-IDF + LogReg baseline (обучается локально за секунды) | `src/triage/attributes/baseline.py`, `train.py` |
| Sentiment/urgency на transformer (обучение тренером классификации в Colab) | `configs/models/{sentiment,urgency}_transformer.yaml` |
| Правила-сигналы urgency (кража, мошенничество, полная потеря связи, экстренный случай, повторное обращение, крупная сумма) с флагом вкл/выкл и абляцией | `src/triage/attributes/rules.py`, `configs/attribute_rules.yaml` |
| `AttributesPredictor` (rules / tfidf / transformer, fallback на rules) | `src/triage/attributes/predictor.py` |
| Маршрутизация: минимум по интенту, critical → L2, negative + high → приоритет выше | `src/triage/routing.py`, `configs/routing.yaml` |
| Гайдлайны NER/urgency/sentiment | `docs/guidelines_ner_urgency.md` |
| Colab-ноутбук | `notebooks/20_p3_ner_attributes.ipynb` |
| Тесты (53 шт., без torch) | `tests/test_ner_*.py`, `tests/test_attributes.py`, `tests/test_routing.py` |

## Карта файлов

```text
configs/
  ner_gazetteers.yaml            # словари и regex для rule-NER (редактируется без кода)
  attribute_rules.yaml           # сигналы urgency + fallback-словари sentiment/urgency
  routing.yaml                   # очереди, приоритеты/SLA, правила эскалации
  models/ner.yaml                # NERTagger.load(cfg) + гиперпараметры обучения NER
  models/attributes.yaml         # AttributesPredictor.load(cfg) + TF-IDF baseline
  models/sentiment_transformer.yaml  # конфиг для train_transformer из triage.classification
  models/urgency_transformer.yaml    # то же для urgency
src/triage/ner/
  bio.py        # tokenize_words, spans_to_bio, bio_to_spans, align_labels_with_tokens
  metrics.py    # evaluate_spans / seqeval_report (strict, IOB2, по типам)
  rules.py      # RuleNER
  model.py      # TransformerNER, GlinerNER (torch/gliner импортируются лениво)
  tagger.py     # NERTagger — публичный API
  train.py      # train_ner, run_train_ner, run_eval_ner
  data.py       # load_split, read_jsonl, write_metrics, git_commit (общие хелперы NER и атрибутов)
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

## Как пользоваться из кода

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

В `router.route(...)` можно передать `sentiment=` и `sentiment_confidence=`. Это необязательные kwargs, сигнатура `route(intent, urgency)` осталась прежней. Пайплайн передаёт оба аргумента.

Перед показом urgency прогоняется через `router.adjust_urgency(intent, urgency)`. Для `lost_stolen` срочность поднимается до `critical`, и показанное значение совпадает с маршрутом. Пайплайн делает это сам.

`AttributesPredictor.predict` возвращает ещё ключ `urgency_signals`. В `TriageResult` (`src/triage/schemas.py`) для него поля нет, но его можно показать в UI как объяснение. То же с причинами маршрута из `route_with_reasons`.

Если весов нет (например, в свежем клоне), оба модуля сами переключаются на правила и пишут warning. Демо при этом не падает.

## Итоговая конфигурация

NER в пайплайне работает на правилах (`backend: rules` в `configs/models/ner.yaml`). На test правила дают F1 0.635 против 0.41 у roberta-base, обученной на шумных silver-сущностях Qwen. На CPU p95 у правил 0.8 ms, у roberta-base 622 ms (`reports/metrics/ner_*.json`, `latency_p3_cpu.json`).

Sentiment и urgency работают на RoBERTa (`backend: transformer` в `configs/models/attributes.yaml`, веса в `models/sentiment_transformer` и `models/urgency_transformer`). Test macro-F1: sentiment 0.85 (TF-IDF 0.82), urgency 0.52 (TF-IDF 0.43). CPU p95 обеих голов вместе — 27 ms. Без torch или весов голова откатывается на TF-IDF (`fallback_tfidf_dir`), а потом на правила.

Правила-сигналы urgency выключены (`urgency_rules.enabled: false`). Решение принималось по val, test использовался только для отчёта:

| Backend | val | test |
| --- | --- | --- |
| transformer | 0.618 → 0.576 (−0.042; 3 fixed / 19 broken) | 0.519 → 0.555 (+0.036) |
| tfidf | 0.597 → 0.532 (−0.065; 3 fixed / 20 broken) | 0.427 → 0.500 (+0.073) |

На val правила вредят, на test помогают. Причина в разметке: val размечен Qwen, и `critical` там меньше 1%, а test размечен по гайдлайнам, и `critical` в нём 7%. Правила совпадают с гайдлайнами, но не с silver.

До обучения ожидания были такие: NER transformer ≥ 0.75 F1, rules заметно ниже на реальных данных (≈ 0.5–0.65, потому что словари не покрывают перефразы и опечатки), GLiNER zero-shot ≈ 0.3–0.5 (наши границы спанов и типы специфичны), sentiment/urgency transformer ≥ 0.75 macro-F1, а правила urgency помогают прежде всего классу `critical`. С NER вышло наоборот: правила обошли модель, обученную на шумных silver-сущностях.

## Локальный запуск (CPU, без torch)

```bash
cd <repo>
# тесты
PYTHONPATH=src python -m pytest -p no:cacheprovider tests/test_ner_bio.py tests/test_ner_rules.py \
    tests/test_ner_attributes_e2e.py tests/test_attributes.py tests/test_routing.py

# rule-NER на фикстуре (метрики в консоль)
PYTHONPATH=src python -c "from triage.ner.train import run_eval_ner; \
print(run_eval_ner(backend='rules', data_path='tests/fixtures/ner_attributes_sample.jsonl', write=False)['f1'])"

# на данных data/processed/*.jsonl:
PYTHONPATH=src python -c "from triage.ner.train import run_eval_ner; run_eval_ner(backend='rules')"
#   -> reports/metrics/ner_rules.json
PYTHONPATH=src python -c "from triage.attributes.train import run_train_attributes; run_train_attributes('tfidf')"
#   -> models/attributes/{sentiment,urgency}_tfidf_logreg/ + reports/metrics/{sentiment,urgency}_tfidf_logreg.json
```

На фикстуре rule-NER даёт entity F1 ≈ 0.99, rules-fallback sentiment — macro-F1 ≈ 0.94, urgency ≈ 0.83. Эти цифры завышены: фикстура маленькая, и её писал тот же человек, что и правила. TF-IDF на 34 train-примерах фикстуры ничего не значит, это только проверка, что код работает.

## Обучение в Colab

Ноутбук `notebooks/20_p3_ner_attributes.ipynb` нужен вместе с данными `data/processed/*.jsonl` и пакетом `triage.classification` в той же ветке. Открывается он в Colab через File → Open notebook → GitHub, runtime — **T4 GPU**, в секреты Colab добавляется `HF_TOKEN`. Дальше Run all. Ячейки идут по порядку:

- §1 статистика данных;
- §2.1 rule-NER → `reports/metrics/ner_rules.json`;
- §2.2 roberta-base NER (~10–15 мин) → `models/ner/roberta-base`, `reports/metrics/ner_roberta-base.json`;
- §2.2 опционально deberta-v3-base (`RUN_DEBERTA = True`);
- §2.3 GLiNER zero-shot → `reports/metrics/ner_gliner.json`;
- §3 TF-IDF sentiment/urgency → `reports/metrics/{sentiment,urgency}_tfidf_logreg.json`;
- §4 transformer через тренер классификации → `reports/metrics/{sentiment,urgency}_transformer.json` (пути задаёт конфиг);
- §5 абляция urgency-правил на val и test → `reports/metrics/urgency_<backend>_rules_ablation.json`;
- §6 latency на CPU → `reports/metrics/latency_p3_cpu.json`;
- §7 копия на Drive (`MyDrive/telecom-triage/p3/`) и скачивание `p3_reports.zip`.

`p3_reports.zip` распаковывается в `reports/`. Веса остаются на Drive. Для демо `models/ner/roberta-base` и `models/{sentiment,urgency}_transformer` копируются в локальный `models/`.

Переключение бэкендов делается в конфигах. В `configs/models/ner.yaml` для обученной модели ставится `backend: model` (путь `model_dir: models/ner/roberta-base` там уже прописан). В `configs/models/attributes.yaml` в обеих головах ставится `backend: transformer` и `model_dir: models/sentiment_transformer` / `models/urgency_transformer`. Флаг `urgency_rules.enabled` выставляется по результату абляции на val.

## Зависимости

Всё нужное есть в `requirements.txt`: `scikit-learn` (+ `joblib`), `seqeval`, `pyyaml`, `numpy`, `pandas`, `transformers`, `torch` и `accelerate` (его требует HF Trainer). `gliner` опционален и ставится только в Colab (`pip install gliner` в ноутбуке), в `requirements.txt` его нет.

## Команды CLI

| Команда | Вызов |
| --- | --- |
| `train-ner` | `from triage.ner.train import run_train_ner; run_train_ner()` (GPU) |
| `eval-ner --backend rules\|model\|gliner` | `from triage.ner.train import run_eval_ner; run_eval_ner(backend=...)` |
| `train-attributes` | `from triage.attributes.train import run_train_attributes; run_train_attributes(model="tfidf")`; с `--model transformer` → `run_train_attributes("transformer")` (GPU, тренер классификации) |
| `eval-attributes` | `from triage.attributes.train import run_attributes_ablation; run_attributes_ablation(split="val")` |

## Решения

Токенизация по словам (`tokenize_words`) одна и та же для обучения, инференса и оценки. Модель учится на словах (`is_split_into_words=True`), метка ставится только на первый сабворд. Все бэкенды оцениваются одинаково: char-спаны → BIO по словам → seqeval strict.

Для NER выбран roberta-base, а не deberta-v3-base. На CPU он быстрее (бюджет p95 < 300 ms на всё без генерации), byte-level BPE лучше переносит опечатки, и с fp16 на T4 проблем нет. deberta включается одной строкой в ноутбуке для сравнения.

Декодирование BIO мягкое: `I-X` без `B-X` начинает новую сущность. Метрика считается по исправленному выходу, то есть по тому, что реально получит пайплайн.

TF-IDF baseline для атрибутов свой, на sklearn. Transformer обучается общим тренером из `triage.classification`.

Sentiment считается без контекста, потому что эмоция видна в самой реплике. Urgency использует контекст из 3 реплик: «уже звонил», «всё ещё не работает» часто видно только из него.

Правила urgency умеют только повышать уровень (`mode: raise`), понизить уровень модели они не могут.

Любая жалоба на неработающую услугу считается `negative` (`docs/guidelines_ner_urgency.md`, §5). Поэтому повышение приоритета по правилу «negative + high» срабатывает только при уверенности sentiment ≥ 0.8.

При `critical` обращение уходит в очередь L2 (`L1_network` → `L2_network`), потому что отказ и эскалация в системе тоже ведут на L2.

Хелперы `load_split` и `write_metrics` лежат в `triage/ner/data.py`, их можно перенести в `triage.utils` или `triage.data`.

Модули отдают настоящие offsets сущностей (`start`/`end`). В LLM-разметке модель возвращает только `{"text", "label"}`, а `start/end` считает код по точной подстроке (подсказка для промпта — `docs/guidelines_ner_urgency.md`, §6).
