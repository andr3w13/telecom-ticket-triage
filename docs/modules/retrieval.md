# База знаний и поиск

Модуль отвечает за синтетическую базу знаний (KB) и поиск статей по реплике клиента. Код лежит в
`src/triage/retrieval/`, статьи в `kb/`, параметры в `configs/retrieval.yaml`.

Коротко о результате. KB содержит 120 статей и покрывает все 53 sub-intent таксономии v1, кроме `other/*`. Для оценки
собран dev-набор из 397 запросов: у 371 есть статья, 26 «неотвечаемых». Поиск поддерживает BM25, dense, hybrid (RRF),
cross-encoder reranker и мягкий учёт intent. Все методы возвращают score в [0, 1], по нему генерация решает, отказывать
или нет. Torch для этих тестов не нужен.

## Файлы

```
kb/
  source/01_network_coverage.yaml … 16_security_fraud.yaml  # статьи (редактировать ЗДЕСЬ), поле basis: corpus|general
                                   # файлы сгруппированы по intent; 12_number_transfer.yaml — бывший number_porting
  source/not_covered.yaml          # темы, которых нет в KB (+ примеры запросов) — для оценки отказа
  kb.jsonl                         # КОНТРАКТ: статьи KBArticle, генерируется build-kb
  COVERAGE.md                      # таблица sub-intent -> kb_id, список статей, темы без статей (генерируется)
configs/retrieval.yaml             # все параметры retrieval (taxonomy_path, метод, поля индекса, BM25, dense, RRF, reranker, intent)
src/triage/retrieval/
  __init__.py        # публичный API: Retriever, load_kb, build_query, run_build_kb, run_eval_retrieval
  kb.py              # load_kb, валидация, build-kb, генерация COVERAGE.md
  text.py            # токенизация + лёгкий стемминг, текст статьи для индекса, build_query
  bm25.py            # BM25Index (rank-bm25) + нормировка score
  dense.py           # DenseEncoder (sentence-transformers, ленивый импорт, кеш эмбеддингов KB)
  rerank.py          # CrossEncoderReranker (ленивый импорт, sigmoid -> вероятность)
  retriever.py       # Retriever: методы, RRF, intent-фильтр, reranker, with_overrides для экспериментов
  metrics.py         # Recall@k, strict Recall@k, MRR@10, AUROC/порог отказа, latency
  evaluate.py        # оценка на dev, отчёты, шум intent, eval-retrieval (run_eval_retrieval), хелперы ноутбука
  eval_candidates.py # майнинг реплик клиентов из корпуса для разметки + маскирование PII
  build_dev_set.py   # ручная разметка dev-набора -> data/eval/retrieval_dev.jsonl
data/eval/retrieval_dev.jsonl      # dev-набор retrieval
reports/metrics/retrieval_*.json            # метрики по методам
reports/retrieval/*_dev_predictions.jsonl   # топ-10 по каждому запросу (для разбора ошибок)
reports/retrieval/*.csv                     # сравнение методов, dense-моделей, отказ, latency (Colab)
notebooks/30_p4_retrieval_eval.ipynb        # Colab (GPU)
tests/test_retrieval_kb.py, test_retrieval_search.py, test_retrieval_hybrid_mock.py
```

Валидатор KB (`build-kb`) проверяет схему, id, соответствие таксономии (файл из `taxonomy_path`) и её версии,
покрытие, длины полей, ссылки между статьями и отсутствие URL и телефонов.

## API

```python
from triage.retrieval import Retriever, load_kb
from triage.utils import load_config

retriever = Retriever.load(load_config("retrieval"))          # {**cfg, "kb_path": ...} тоже работает
hits = retriever.search(query, intent="mobile_data", k=5)       # list[ArticleHit(kb_id, title, score)]
hits = retriever.search_turn(text, context, intent=..., k=5)    # запрос собирается из реплики + контекста
out = retriever.predict(text, context, intent=...)              # {"query": str, "articles": [dict]} — интерфейс модулей
articles = {a.kb_id: a for a in load_kb("kb/kb.jsonl")}         # полные статьи по kb_id
```

`Retriever.load(cfg)` — classmethod, он читает `kb_path` из cfg (по умолчанию `kb/kb.jsonl`). Старый ключ
`methods: [...]` тоже понимается, тогда берётся первый метод.

Intent работает как мягкий приор. `pipeline.py` передаёт intent классификатора, только если его confidence ≥ 0.5, иначе
`intent=None`. Для `intent="other"` фильтр не применяется.

Если `sentence-transformers` или `torch` не установлены, а в конфиге стоит `dense`, `hybrid` или reranker, `load` пишет
warning и работает как BM25 (`fallback_to_bm25: true`). Демо при этом не падает.

Порядок хитов и есть ранжирование. Для порога отказа нужно брать `max(hit.score for hit in hits)`: у hybrid порядок
задаёт RRF, а score считается отдельно и калибруется, поэтому у первого хита score не обязательно самый большой.

## Шкала score

Все методы возвращают `ArticleHit.score ∈ [0, 1]`. Intent-фильтр меняет только порядок и score не трогает, так что
порог не зависит от классификатора.

| Метод (`method` / `rerank.enabled`) | Как считается score | Диапазон | Комментарий |
|---|---|---|---|
| `bm25` | `s / (s + k)`, `s` — сырой BM25, `k = bm25.score_norm_k = 12` (≈ медиана top-1 BM25 на dev) | [0, 1) | монотонно, не зависит от других документов; 0.5 ≈ «типичное совпадение» |
| `dense` | косинус нормированных эмбеддингов, обрезан до [0, 1] | [0, 1] | у bge косинусы обычно 0.3–0.9 (сжатая шкала) |
| `hybrid` | порядок — weighted RRF; score — `(w_bm25·bm25_norm + w_dense·cos) / (w_bm25 + w_dense)` | [0, 1] | сами RRF-значения зависят только от рангов, порог по ним бессмысленен |
| `+ rerank` | `sigmoid(logit)` cross-encoder для top-N кандидатов; остальные статьи получают 0 | [0, 1] | вероятность релевантности |

Порог зависит от метода, при смене метода его надо калибровать заново. Для BM25 на dev
(`reports/metrics/retrieval_bm25.json → metrics.refusal`) AUROC 0.781, предложенный порог 0.413: он оставляет 86%
запросов со статьёй и отказывает в 65% «неотвечаемых». Разделение слабое, потому что BM25 находит статью с похожими
словами («cyber insurance» → KB-110 про страховку телефона, «parental controls on my game console» → KB-119). Для
hybrid + intent в `configs/retrieval.yaml` записан порог 0.47 (`refusal_score_threshold`, AUROC 0.82, оставляет 91%
отвечаемых, отказывает в 65% неотвечаемых). Сам retriever этот ключ не читает. В генерации порог задаётся отдельно,
в `configs/generation.yaml → refusal.min_retrieval_score`.

## База знаний

### Как устроена

Одна YAML-статья содержит поля `kb_id, title, intent, sub_intents[], symptoms[], steps[], preconditions, escalation, basis`.
`source: "synthetic"` добавляет `build-kb`, а `basis` в `kb.jsonl` не попадает, так что контракт `KBArticle` не менялся.

Статьи написаны на английском, как и корпус. Шаги конкретные, их можно проверить: пути меню вида
`Settings > Cellular > ...`, `Union Mobile app > Billing > AutoPay`, `*#06#`. Реальных URL и телефонов нет. У каждой
статьи есть условия применимости (`preconditions`) и явный критерий эскалации (`escalation`).

Политики вымышленного оператора (сроки, лимиты) одинаковы во всех статьях: зачисление кредита — 24 часа, возврат на
карту — 5–10 рабочих дней, спор по счёту — 60 дней, SIM PIN — 3 попытки, PUK — 10 попыток, перенос номера — до 3
рабочих дней, outage-кредит — при простое > 24 ч; возврат или обмен товара — 30 дней, доставка — 3–5 рабочих дней,
гарантия на аксессуары Union Mobile — 12 месяцев, ремонт — 5–7 рабочих дней, страховой случай нужно заявить в течение
60 дней, подключить страховку — в течение 30 дней после покупки, кредит за trade-in — 2–3 недели, корзина облака — 30
дней. Числа в статьях указаны явно, потому что groundedness-чекер генерации требует, чтобы каждое число из драфта было
в статье.

Статьи ссылаются друг на друга (`KB-018`). Валидатор проверяет, что такие ссылки существуют, а в текст для индекса они
не попадают.

### Какие статьи опираются на корпус

95 статей помечены `basis: corpus`. Тема и формулировки симптомов взяты из реальных реплик клиентов (просмотрено
~37 тыс. диалогов, первые 600k строк), часть шагов взята из советов агентов: перезагрузка и Airplane mode,
`Settings > General > Software Update`, смена режима сети LTE/4G, `Reset Network Settings`, эскалация в инженерную
команду при проблеме в районе, проверка outage и отсутствие ETA, вкладка Data Usage и алерты,
`Settings > Connections > Data usage`, courtesy credit при овередже или сбое AutoPay, пропорциональный возврат при
отмене, кредит за ненужную функцию (call waiting), подтверждение billing address при сбое оплаты, Find My Phone в
приложении, команда по потерянным устройствам, включение роуминга
`Wireless & networks > Mobile networks > International roaming`, travel notification, тарифы роуминга по странам в
приложении, APN для работы за границей, `Settings > Messages` для MMS, Backup & Transfer на новый телефон, сброс
настроек голосовой почты «сигналом» на телефон, *#06# для IMEI.

Для статей v1 (KB-103–120) просмотрены ещё ~120 реплик клиентов и ответы агентов. Оттуда взяты советы закрыть фоновые
приложения и проверить батарею, проверка recall/safety notice, повторное сопряжение Bluetooth, кнопки Mute/Add call,
0% financing, возврат в течение 30 дней в оригинальной упаковке, страховка покрывает accidental damage и кражу, статус
заявки, программа утилизации со скидкой, Cloud DVR и подписки, логи бэкапа в приложении, IoT-планы (1 GB + SMS),
подарочные карты только для услуг Union Mobile, «Screen Time» и фильтрация контента, «никогда не переходить по
подозрительным ссылкам».

Конкретные сроки и лимиты придуманы. Корпус синтетический и противоречивый, у агентов встречаются несуществующие номера
`1-800-...`, их мы в статьи не переносили.

Статьи с `basis: corpus`: KB-001–005, 007, 009–014, 016–030, 032, 034, 036, 037, 039–041, 043, 046–061, 063, 070–075,
078–092, 096, 098, 099, 102–120.

Статьи с `basis: general` (25 шт., общие знания о поддержке мобильной связи): KB-006, 008, 015, 031, 033, 035, 038,
042, 044, 045, 062, 064–069, 076, 077, 093–095, 097, 100, 101.

### Чего в KB нет

Список лежит в `kb/source/not_covered.yaml`, он же выводится разделом в `kb/COVERAGE.md`. Это 13 тем: кибер-страховка,
решения по кредиту и кредитному лимиту, оплата своей картой в магазинах приложений, контент внутри сторонних игр и
приложений, бизнес-телефония (cloud PBX), MDM и developer API, отключения электричества, домашний интернет и
стационарный телефон, accessibility, проблемы с 911, юридические запросы, жалобы на сотрудников, магазины и вакансии,
настройки AR/VR-гарнитур и других устройств, которые не телефоны. Большинство из них реально встречаются в корпусе. Для
каждой темы указан `nearest_intent`, это hard negatives для порога отказа. Темы, которые в v0 были «не в KB», а в v1
получили статьи (страховка, ремонт, аксессуары, утилизация, приложения, облако, стриминг, IoT, кошелёк, родительский
контроль), из списка убраны.

### Как править KB

1. Отредактировать `kb/source/<NN>_<intent>.yaml`. Новый id — следующий свободный (сейчас `KB-121`). Старые id не
   менять, на них ссылается dev-набор. Порядок id внутри файлов не важен, `kb.jsonl` сортируется при записи.
2. `PYTHONPATH=src python -c "from triage.retrieval import run_build_kb; run_build_kb()"` (или CLI `build-kb`).
3. `pytest tests/test_retrieval_kb.py`: тест проверяет, что `kb.jsonl` синхронизирован с YAML.
4. Перезапустить `eval-retrieval` и сравнить метрики.

## Таксономия v1

KB и dev-набор размечены по v1 (`version: 1`): 16 intent, новые `equipment`, `digital_services`, `security_fraud` и
`device_support/call_features`, а `number_porting` удалён. Валидатор читает таксономию из `taxonomy_path` в
`configs/retrieval.yaml` (по умолчанию `configs/taxonomy.yaml`) и сверяет её `version` с `kb_taxonomy_version: 1`. Если
версии не совпадают, первая ошибка будет «configs/taxonomy.yaml is v0, but the KB is labeled for v1». Собрать KB под
другой файл таксономии можно через `run_build_kb(taxonomy_path=...)`, тесты покрытия читают путь из
`TRIAGE_TAXONOMY_PATH`.

Статьи, написанные под v0, перенесены по `v0_to_v1` и по смыслу:

| Статьи | v0 | v1 |
|---|---|---|
| KB-094, 095 (port-in) | `number_porting/port_in` | `plan_change/plan_info` |
| KB-096, 097 (port-out) | `number_porting/port_out` | `account/cancellation` |
| KB-065, 066 (PUK, SIM PIN) | `sim_esim/puk_locked` | `sim_esim/replacement` |
| KB-067, 068, 069 (eSIM) | `sim_esim/activation`, `esim_transfer` | `sim_esim/activation` |
| KB-090, 091 (Wi-Fi Calling, переадресация) | `device_support/settings` | `device_support/call_features` |
| KB-092 (спам-звонки) | `device_support/settings` | `security_fraud/spam_scam` |
| KB-030 (мошеннические списания), KB-102 (SIM swap) | `billing`, `lost_stolen` | `security_fraud/account_compromised` |
| KB-072 (защита персональных данных, + права приложений) | `account/personal_data` | `security_fraud/privacy_concern` |
| KB-047 (право на апгрейд телефона; trade-in вынесен в KB-111) | `plan_change/upgrade` | `equipment/purchase_upgrade` |

Новые статьи v1 (все `basis: corpus`). В `device_support`: KB-103 батарея и перегрев, KB-104 Bluetooth, KB-105
конференц-связь и caller ID. В `equipment`: KB-106 покупка, рассрочка и статус заказа, KB-107 покупка аксессуаров,
KB-108 аксессуар не работает или не доставлен, KB-109 ремонт и гарантия, KB-110 страховка (покрытие, заявка, отмена),
KB-111 trade-in и утилизация, KB-112 возврат и обмен. В `digital_services`: KB-113 стриминг тормозит или пишет
«not authorized», KB-114 подписки (TV, Cloud DVR, игры, сторонние списания), KB-115 облако и бэкап, KB-116 IoT и умный
дом, KB-117 приложения и геолокация, KB-118 кошелёк, бесконтактная оплата и подарочные карты, KB-119 родительский
контроль, фильтрация и VPN. В `security_fraud`: KB-120 фишинг и мошеннические сообщения.

Несколько мест разметки спорные. KB-092 (блокировка спама) отнесена к `security_fraud/spam_scam`, хотя «call blocking»
упомянут в `call_features`. KB-030 (мошеннические списания) лежит в `security_fraud`, а не в `billing`. Bluetooth-колонки
и наушники можно считать проблемой сопряжения (`device_support/settings`) или аксессуаром (`equipment/accessories`): в dev
такие запросы помечены `settings`, а в relevant стоят обе статьи.

## Dev-набор `data/eval/retrieval_dev.jsonl`

| Источник | n | Описание |
|---|---|---|
| `corpus`, answerable | 246 | реальные реплики клиентов (с контекстом ≤ 3 реплик), PII замаскированы, вручную сопоставлены со статьями |
| `paraphrase`, answerable | 120 | перефразы «голосом клиента», по 1+ на статью для статей без корпусных примеров |
| `paraphrase_context` | 5 | короткие реплики («yes, still nothing»), смысл которых — в контексте |
| unanswerable (`relevant_kb_ids: []`) | 26 | 9 из корпуса + 17 перефраз на темы из `not_covered.yaml` |

Запросы dev-001…263 составляли набор v0. Их метки переведены на v1, и 16 запросов, которые в v0 были «неотвечаемыми»,
в v1 получили статьи (id не менялись). Запросы dev-264…397 добавлены для v1: 98 реплик корпуса по новым sub-intent (из
них 5 «неотвечаемых»), 24 перефразы и 12 новых «неотвечаемых».

Формат строки: `{id, query, context[], intent, sub_intent, relevant_kb_ids[], answerable, source, conversation_id?, turn_idx?}`.
В `relevant_kb_ids` может быть несколько допустимых статей, например KB-001 и KB-003 для «нет сигнала, возможно авария».

`eval_candidates.py` выбирает реплики по ключевым словам для каждого sub-intent (seed 42) и маскирует PIN, телефоны,
номера и имена. Каждую реплику прочитали и разметили вручную, нерелевантные выбросили, оставшиеся имена удалили руками
(`NAME_FIXES` в `build_dev_set.py`). Набор пересобирается один в один:

```bash
PYTHONPATH=src python -m triage.retrieval.eval_candidates --nrows 600000 --per-pattern 7 --seed 42 --out data/interim/retrieval_candidates.jsonl
PYTHONPATH=src python -m triage.retrieval.build_dev_set --candidates data/interim/retrieval_candidates.jsonl --out data/eval/retrieval_dev.jsonl
```

Dev-набор пересекается по `conversation_id` с корпусом, из которого сэмплировались train и test классификаторов. Для
retrieval это не утечка, модель на этих данных не обучается.

### Ограничения dev-набора

Статьи и перефразы писал один человек, поэтому лексическое пересечение завышает BM25 на перефразах. На корпусных
запросах метрики сопоставимые (R@5 0.963 против 0.950), это немного успокаивает. Параметры (поля индекса, буст) выбраны
на этом же dev, так что метрики dev оптимистичны. Разметку делал один аннотатор, κ нет. Sub-intent в корпусе
распределены неравномерно: `sms_not_sent`, PUK и перенос номера почти не встречаются, их покрывают перефразы. И статьи
v1, как и статьи v0, писались после чтения тех же реплик, что попали в dev.

Отдельного test-набора для retrieval нет. Его можно собрать из gold test классификации: для каждого примера с
`intent != other` взять кандидатов из `kb/COVERAGE.md` по его `intent/sub_intent`
(`validate_kb(...)["coverage"]["<intent>/<sub_intent>"]`), вручную оставить в `relevant_kb_ids` только статьи, которые
реально отвечают на реплику (или поставить `answerable: false`), и сохранить в `data/eval/retrieval_test.jsonl` в том же
формате (`source: "gold_test"`). Оценка запускается с
`overrides={"eval": {**cfg["eval"], "dev_path": "data/eval/retrieval_test.jsonl"}}`, отчёт пишется со `split="test"`. На
test ничего не подбирается. Вариант с intent от классификатора вместо gold считается через
`evaluate(r, examples, intents=<предсказания>)`.

## Результаты

### BM25 (dev, локально, CPU)

| Вариант | R@1 | R@3 | R@5 | R@10 | MRR@10 | refusal AUROC | p95 |
|---|---|---|---|---|---|---|---|
| `bm25` | 0.760 | 0.930 | 0.960 | 0.981 | 0.848 | 0.781 | ~1 ms |
| `bm25_intent` (gold intent, буст 0.3) | 0.841 | 0.968 | 0.976 | 0.995 | 0.901 | 0.781 | ~1 ms |

Цель проекта Recall@5 ≥ 0.90 на dev достигается уже BM25 (KB v1, 120 статей, dev 397). Новые intent ищутся хорошо:
R@5 у `equipment` 1.000 (n = 52), у `digital_services` 0.978 (45), у `security_fraud` 0.909 (22). Слабее всего
`network_coverage` (R@5 0.857) и `roaming` (0.885). R@1 низкий у `roaming` и `network_coverage` (~0.5), у `billing` и
`plan_change` (~0.65): там несколько похожих статей. Для сравнения, на v0 (KB 102 статьи, dev 263) было R@5 0.958 и
MRR 0.819.

### Устойчивость к ошибкам intent

В `retrieval_bm25_intent_noise.json` gold intent с вероятностью p заменяется случайным неверным:

| p | 0 | 0.1 | 0.2 | 0.3 | 0.5 | без intent |
|---|---|---|---|---|---|---|
| R@5, мягкий буст 0.3 | 0.976 | 0.973 | 0.973 | 0.968 | 0.968 | 0.960 |
| R@5, жёсткий фильтр | 1.000 | 0.903 | 0.801 | 0.720 | 0.553 | 0.960 |

Жёсткий фильтр опасен: при 30% ошибок R@5 падает до 0.72. Мягкий буст даже при 50% ошибок не хуже поиска без intent.
Поэтому по умолчанию стоит `intent_filter.mode: boost`.

### Сравнение методов (Colab, dev)

Из `reports/retrieval/comparison_dev.csv`, `_intent` означает gold intent как буст:

| Метод | R@1 | R@3 | R@5 | R@10 | MRR@10 | refusal AUROC | порог |
|---|---|---|---|---|---|---|---|
| `bm25` | 0.760 | 0.930 | 0.960 | 0.981 | 0.848 | 0.781 | 0.413 |
| `bm25_intent` | 0.841 | 0.968 | 0.976 | 0.995 | 0.901 | 0.781 | 0.413 |
| `dense` | 0.857 | 0.943 | 0.970 | 0.992 | 0.908 | 0.850 | 0.647 |
| `dense_intent` | 0.914 | 0.987 | 1.000 | 1.000 | 0.950 | 0.845 | 0.584 |
| `hybrid` | 0.844 | 0.976 | 0.989 | 1.000 | 0.908 | 0.827 | 0.469 |
| `hybrid_intent` | 0.911 | 0.992 | 1.000 | 1.000 | 0.949 | 0.824 | 0.469 |
| `bm25_rerank` | 0.841 | 0.968 | 0.984 | 0.995 | 0.906 | 0.843 | 0.080 |
| `bm25_rerank_intent` | 0.900 | 0.984 | 0.997 | 0.997 | 0.943 | 0.843 | 0.060 |
| `hybrid_rerank` | 0.830 | 0.970 | 0.989 | 1.000 | 0.901 | 0.842 | 0.126 |
| `hybrid_rerank_intent` | 0.887 | 0.987 | 1.000 | 1.000 | 0.937 | 0.850 | 0.089 |

Latency по `reports/retrieval/latency.csv`: на CPU p95 у bm25 1.3 ms, у hybrid без reranker 180 ms, у hybrid + intent +
reranker 3.6 s. На GPU те же варианты дают 1.5 ms, 23 ms и 118 ms.

По этим цифрам в `configs/retrieval.yaml` выбран `method: hybrid` с весами `{bm25: 0.5, dense: 1.0}` (на сетке весов
лучший MRR@10 0.925 против 0.908 при 1.0/1.0). Reranker выключен: на dev он не улучшает hybrid + intent (MRR 0.938
против 0.949), а p95 на CPU растёт до 3.6 s. Буст по intent снижен до 0.1: при 20% ошибочных intent у него лучший MRR
(0.935, у 0.3 — 0.911, у 0.5 — 0.873), а классификатор ошибается в intent примерно в 25% случаев.

### Разбор ошибок BM25

В `reports/retrieval/bm25_dev_predictions.jsonl` у 89 из 371 запроса промах на R@1, 15 запросов не попали в топ-5.
Ошибки делятся на шесть групп.

1. Длинные шумные реплики корпуса. Короткий ключевой сигнал («"no service"») тонет среди «account number»,
   «frustrating», «coverage», и наверх выходят KB-079 или KB-071. Это лечат dense и rerank.
2. Синонимы без общих слов: «gigs» ↔ data, «pay as you go / credit» ↔ prepaid top-up, «zero bars» ↔ no service,
   «network down» ↔ outage, «bought on amazon, will it work» ↔ compatibility. Это лечит dense.
3. Близкие статьи одного intent: KB-055 (включить роуминг), KB-056 (тарифы и пассы) и KB-060 (как сэкономить);
   KB-037/038/039 (оплата). Часто допустимы обе статьи, страдает R@1, но не R@3.
4. Реплики без смысла вне контекста, например «it happens all the time». Контекст берётся только из реплик клиента и
   только для коротких сообщений (< 8 слов). Частично помогает буст по intent классификатора.
5. Hard negatives для отказа: «power outage» (→ KB-003), «cyber insurance» (→ KB-110 страховка телефона),
   «parental controls on my game console» (→ KB-119), «credit limit for a new phone» (→ KB-106). BM25 даёт им высокий
   score.
6. Новые темы v1: вопросы о приватности без слов из статьи («app permissions and privacy policies», KB-072 не в
   топ-10), «plan with more data for streaming» (находит стриминг, а нужен KB-046), общие «trouble with my apps».

Синонимы из разбора («gigs», «pay as you go», «zero bars») можно дописать в симптомы, но это будет подгонка под dev.

## Принятые решения

Статья для индекса представлена как `title + symptoms` (`index_fields`). Симптомы написаны голосом клиента, как
запросы. Шаги (steps) на dev ухудшают BM25 (R@5 0.960 → 0.927, MRR 0.848 → 0.795): в шагах много общих слов
(«restart», «settings», «app»), которые есть во всех статьях. Повтор полей (вес 2) и `sub_intents` эффекта не дали.
Для dense это сравнивалось в ноутбуке (`dense.index_fields`). Для reranker по умолчанию берётся title+symptoms+steps,
cross-encoder читает пару целиком и выигрывает от содержания статьи.

Запрос — это реплика клиента. Если в ней меньше 8 слов, к ней добавляются предыдущие реплики клиента из контекста
(≤ 3 последних реплик диалога). Реплики агента не берём: это приветствия, верификация и шаблоны («Can you tell me
more…»). На dev без контекста R@5 0.951, с контекстом 0.960. Функция своя (`build_query`), а не `build_input` из
классификации: тот добавляет реплики агента и маркер `[MSG]`, а для BM25 это шум.

BM25 — `rank-bm25` Okapi с k1 = 1.2 и b = 0.75 (стандартные значения; k1 = 1.5 даёт +0.01, подгонять не стали). Плюс
лёгкий суффиксный стемминг без зависимостей (+0.03–0.09 R@1), стоп-слова и слова-паразиты диалогов («hi», «calling»).

Dense-модель — `BAAI/bge-base-en-v1.5`. Она английская, 110M параметров (быстро на CPU, ~10–50 ms на запрос), одна из
лучших в своём размере на MTEB retrieval и не требует префиксов для документов. В ноутбуке с ней сравнивались
`bge-small-en-v1.5` и `intfloat/e5-base-v2` (`reports/retrieval/dense_models_dev.csv`), из трёх моделей лучший MRR@10
у bge-base. KB маленькая, 120 статей, поэтому эмбеддинги считаются при загрузке и кешируются в `data/cache/retrieval/`.

Hybrid — weighted RRF с k = 60. RRF не требует сопоставимых шкал BM25 и косинуса и устойчив. Score для порога
считается отдельно (см. «Шкала score»).

Reranker — `BAAI/bge-reranker-base`, переранжирует top-N (20) первого этапа. Intent-приор применяется и до выбора
кандидатов, и после реранжирования. В итоговом конфиге reranker выключен.

Intent — мягкий буст: `ranking_key *= (1 + boost)` для статей нужного intent. Режим `filter` оставлен для
экспериментов.

## Локальный запуск (CPU, без torch)

```bash
# валидация и сборка KB -> kb/kb.jsonl, kb/COVERAGE.md
PYTHONPATH=src python -c "from triage.retrieval import run_build_kb; run_build_kb()"
PYTHONPATH=src python -c "from triage.retrieval import run_build_kb; run_build_kb(check_only=True)"   # только проверить kb.jsonl
# оценка BM25 и BM25+intent на dev (+ симуляция ошибок intent) -> reports/metrics/retrieval_bm25*.json
PYTHONPATH=src python -c "from triage.retrieval import run_eval_retrieval; run_eval_retrieval(methods=['bm25'], noise_sweep=True)"
# поиск руками
PYTHONPATH=src python -c "from triage.retrieval import Retriever; from triage.utils import load_config; print(Retriever.load(load_config('retrieval')).search('my phone was stolen', k=3))"
# тесты
PYTHONPATH=src python -m pytest -p no:cacheprovider tests/test_retrieval_*.py
```

После `pip install -e .` префикс `PYTHONPATH=src` не нужен.

Те же действия есть в CLI:

| Команда | Функция | Аргументы |
|---|---|---|
| `build-kb` | `triage.retrieval.run_build_kb(config_name="retrieval", check_only=False, strict=True, taxonomy_path=None)` | `--check` → `check_only=True` |
| `eval-retrieval` | `triage.retrieval.run_eval_retrieval(config_name="retrieval", methods=None, intent_modes=("none", "gold"), rerank=None, overrides=None, noise_sweep=False, write=True)` | — |

`run_build_kb` бросает `ValueError` при ошибках валидации, это удобно для CI. Без dense-зависимостей
`run_eval_retrieval(methods=["hybrid"])` откатится на BM25, и в имени файла отчёта будет `bm25`.

## Colab (`notebooks/30_p4_retrieval_eval.ipynb`)

1. Открыть ноутбук в Colab, Runtime → T4 GPU. В ячейке параметров оставить `BRANCH = "main"`.
2. По желанию добавить секрет `HF_TOKEN`. Разрешить доступ к Google Drive: туда пишется кеш эмбеддингов
   (`/content/drive/MyDrive/telecom-triage/retrieval/cache`) и копия zip с отчётами.
3. Run all (~10–15 мин). Ноутбук скачает bge-base, bge-small, e5-base-v2 и bge-reranker-base.
4. Скачается `p4_retrieval_reports.zip` (копия будет на Drive). Внутри
   `reports/metrics/retrieval_{bm25,dense,hybrid}{,_intent}{,_rerank}.json` и `retrieval_best_hybrid*.json`, таблицы
   `reports/retrieval/comparison_dev.csv`, `dense_models_dev.csv`, `intent_noise_dev.csv`, `refusal_dev.csv`,
   `latency.csv`, `errors_best_dev.csv`, `colab_summary.json`, `*_predictions.jsonl` и графики
   `reports/figures/retrieval_*.png`.
5. Последняя ячейка печатает строку «Вписать в configs/retrieval.yaml: {...}» с `method`, `hybrid`,
   `intent_filter.boost` и `rerank`. Если CPU p95 с reranker (таблица latency) больше ~250 ms, в демо лучше
   `rerank.enabled: false`, меньший `top_n` или `dense.model: BAAI/bge-small-en-v1.5`.
6. `suggested_threshold` для выбранного метода — стартовое значение для
   `configs/generation.yaml → refusal.min_retrieval_score`.

## Зависимости

Всё есть в `requirements.txt`. Для BM25 нужны `rank-bm25`, `numpy`, `pyyaml`, `pydantic`, для `eval_candidates.py` ещё
`pandas`. Dense и reranker требуют `sentence-transformers` и `torch`; импорт ленивый, и без них поиск откатывается на
BM25. Ноутбуку для графиков нужен `matplotlib`.

## Контракты

`KBArticle` и `ArticleHit` используются как есть, `kb/kb.jsonl` соответствует схеме. Время поиска пишется в
`TriageResult.latency_ms` под ключом `retrieval`.
