# P4 — KB + Retrieval: handoff

Ветка `feat/kb-retrieval`. Владелец зоны: P4 (Search Engineer). Документ для человека, который продолжит работу,
и для интегратора (P1) и генерации (P5).

## 1. Что сделано

| Задача | Статус | Где |
|---|---|---|
| Синтетическая KB: 120 статей, все 53 sub-intent таксономии **v1** (кроме `other/*`) | ✅ | `kb/source/*.yaml` → `kb/kb.jsonl` |
| Валидатор KB (`build-kb`): схема, id, таксономия (файл из `taxonomy_path` конфига), версия таксономии, покрытие, длины, ссылки, нет URL/телефонов | ✅ | `src/triage/retrieval/kb.py` |
| Документ покрытия + список тем, которых в KB специально нет (13 тем) | ✅ | `kb/COVERAGE.md` (генерируется), `kb/source/not_covered.yaml` |
| Retriever: BM25, dense, hybrid (RRF), cross-encoder reranker, мягкий intent-фильтр | ✅ (dense/rerank проверены только на фейковых моделях) | `src/triage/retrieval/retriever.py` |
| Score в [0, 1] для всех методов (для порога отказа P5) | ✅ | раздел 4 |
| Dev-набор: 397 запросов (371 со статьёй + 26 «неотвечаемых»), метки по таксономии v1 | ✅ | `data/eval/retrieval_dev.jsonl` |
| Метрики BM25 и BM25+intent на dev, симуляция ошибок intent | ✅ | `reports/metrics/retrieval_bm25*.json` |
| Colab-ноутбук: dense / hybrid / rerank, подбор параметров, latency | ✅ (не запускался на GPU) | `notebooks/30_p4_retrieval_eval.ipynb` |
| Тесты (54 шт., без torch; 2 из них ждут v1 в `configs/taxonomy.yaml`, см. раздел 5a) | ✅ | `tests/test_retrieval_*.py` |

## 2. Карта файлов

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
  build_dev_set.py   # ручная разметка dev-набора (метки P4) -> data/eval/retrieval_dev.jsonl
data/eval/retrieval_dev.jsonl      # dev-набор retrieval
reports/metrics/retrieval_bm25.json, retrieval_bm25_intent.json, retrieval_bm25_intent_noise.json
reports/retrieval/*_dev_predictions.jsonl   # топ-10 по каждому запросу (для разбора ошибок)
notebooks/30_p4_retrieval_eval.ipynb        # Colab (GPU)
tests/test_retrieval_kb.py, test_retrieval_search.py, test_retrieval_hybrid_mock.py
```

## 3. API для интеграции (P1 / P5)

```python
from triage.retrieval import Retriever, load_kb
from triage.utils import load_config

retriever = Retriever.load(load_config("retrieval"))          # P5 так и делает: {**cfg, "kb_path": ...} тоже работает
hits = retriever.search(query, intent="mobile_data", k=5)       # list[ArticleHit(kb_id, title, score)]
hits = retriever.search_turn(text, context, intent=..., k=5)    # запрос собирается из реплики + контекста
out = retriever.predict(text, context, intent=...)              # {"query": str, "articles": [dict]} — интерфейс модулей
articles = {a.kb_id: a for a in load_kb("kb/kb.jsonl")}         # полные статьи по kb_id (как у P5)
```

* `Retriever.load(cfg)` — classmethod (как у P2). Читает `kb_path` из cfg (по умолчанию `kb/kb.jsonl`).
  Старый ключ `methods: [...]` из CP0 тоже понимается (берётся первый метод).
* `intent` — **мягкий приор**. Рекомендация для `pipeline.py`: передавать intent классификатора, только если его
  confidence ≥ 0.5, иначе `intent=None`. Для `intent="other"` фильтр не применяется.
* Если `sentence-transformers`/`torch` не установлены, а в конфиге `dense`/`hybrid`/reranker, `load` пишет warning и
  работает как BM25 (`fallback_to_bm25: true`). Демо не упадёт.
* Порядок хитов = ранжирование. **Для порога отказа берите `max(hit.score for hit in hits)`** (P5 так и делает):
  у hybrid порядок задаёт RRF, а score — отдельная калиброванная величина, поэтому первый хит не обязательно имеет
  наибольший score.

## 4. Шкала score (важно для порога отказа P5)

Все методы возвращают `ArticleHit.score ∈ [0, 1]`. Intent-фильтр меняет **только порядок**, score не трогает,
поэтому порог не зависит от классификатора.

| Метод (`method` / `rerank.enabled`) | Как считается score | Диапазон | Комментарий |
|---|---|---|---|
| `bm25` | `s / (s + k)`, `s` — сырой BM25, `k = bm25.score_norm_k = 12` (≈ медиана top-1 BM25 на dev) | [0, 1) | монотонно, не зависит от других документов; 0.5 ≈ «типичное совпадение» |
| `dense` | косинус нормированных эмбеддингов, обрезан до [0, 1] | [0, 1] | у bge косинусы обычно 0.3–0.9 (сжатая шкала) |
| `hybrid` | порядок — weighted RRF; score — `(w_bm25·bm25_norm + w_dense·cos) / (w_bm25 + w_dense)` | [0, 1] | сами RRF-значения зависят только от рангов, порог по ним бессмысленен |
| `+ rerank` | `sigmoid(logit)` cross-encoder для top-N кандидатов; остальные статьи получают 0 | [0, 1] | лучшая шкала для порога (вероятность релевантности) |

**Рекомендуемый метод по умолчанию:** сейчас в конфиге `method: bm25` — это единственное, что реально проверено.
Ожидаемый победитель — `hybrid` (+ intent-буст, + reranker, если укладывается в latency на CPU). После Colab-прогона
поставить в `configs/retrieval.yaml` конфигурацию, которую печатает последняя ячейка ноутбука, и порог из раздела 6
ноутбука. **Порог зависит от метода:** при смене метода его надо перекалибровать.

Для BM25 на dev (`reports/metrics/retrieval_bm25.json → metrics.refusal`): AUROC 0.781, предложенный порог 0.413
(оставляет 86% запросов со статьёй, отказывает в 65% «неотвечаемых»). Это слабое разделение — BM25 находит статью с
похожими словами («cyber insurance» → KB-110 про страховку телефона, «parental controls on my game console» → KB-119).
Reranker должен разделять лучше.

## 5. База знаний

### Как устроена
* Одна YAML-статья: `kb_id, title, intent, sub_intents[], symptoms[], steps[], preconditions, escalation, basis`.
  `source: "synthetic"` добавляет `build-kb`; `basis` в `kb.jsonl` не попадает (контракт `KBArticle` не менялся).
* Тексты статей — на английском (корпус английский). Шаги конкретные и проверяемые (пути меню вида
  `Settings > Cellular > ...`, `Union Mobile app > Billing > AutoPay`, `*#06#`), без реальных URL и телефонов.
  У каждой статьи есть условия применимости (`preconditions`) и явный критерий эскалации (`escalation`).
* Политики вымышленного оператора (сроки, лимиты) согласованы между статьями: зачисление кредита — 24 часа,
  возврат на карту — 5–10 рабочих дней, спор по счёту — 60 дней, SIM PIN — 3 попытки, PUK — 10 попыток,
  перенос номера — до 3 рабочих дней, outage-кредит — при простое > 24 ч; возврат/обмен товара — 30 дней,
  доставка — 3–5 рабочих дней, гарантия на аксессуары Union Mobile — 12 месяцев, ремонт — 5–7 рабочих дней,
  страховой случай — заявить в течение 60 дней, подключить страховку — в течение 30 дней после покупки,
  кредит за trade-in — 2–3 недели, корзина облака — 30 дней. Groundedness-чекер P5 требует, чтобы числа
  в драфте были в статье, — поэтому числа в статьях указаны явно.
* Статьи ссылаются друг на друга (`KB-018`); валидатор проверяет, что ссылки существуют. Для индекса ссылки вырезаются.

### Какие статьи опираются на корпус (`basis: corpus`, 95 шт.)
Тема и формулировки симптомов взяты из реальных реплик клиентов (просмотрено ~37 тыс. диалогов, первые 600k строк),
часть шагов — из советов агентов: перезагрузка и Airplane mode, `Settings > General > Software Update`,
смена режима сети LTE/4G, `Reset Network Settings`, эскалация в инженерную команду при проблеме в районе, проверка
outage и отсутствие ETA, вкладка Data Usage + алерты, `Settings > Connections > Data usage`, courtesy credit при
овередже/сбое AutoPay, пропорциональный возврат при отмене, кредит за ненужную функцию (call waiting),
подтверждение billing address при сбое оплаты, Find My Phone в приложении, команда по потерянным устройствам,
включение роуминга `Wireless & networks > Mobile networks > International roaming`, travel notification,
тарифы роуминга по странам в приложении, APN для работы за границей, `Settings > Messages` для MMS, Backup & Transfer
на новый телефон, сброс настроек голосовой почты «сигналом» на телефон, *#06# для IMEI. Для статей v1 (KB-103–120)
просмотрены ~120 новых реплик клиентов и ответы агентов: закрыть фоновые приложения и проверить батарею, проверка
recall/safety notice, повторное сопряжение Bluetooth, кнопки Mute/Add call, 0% financing, возврат в течение 30 дней
в оригинальной упаковке, страховка покрывает accidental damage и кражу, статус заявки, программа утилизации со скидкой,
Cloud DVR/подписки, логи бэкапа в приложении, IoT-планы (1 GB + SMS), подарочные карты только для услуг Union Mobile,
«Screen Time» и фильтрация контента, «никогда не переходить по подозрительным ссылкам».
Конкретные сроки/лимиты придуманы (корпус синтетический и противоречивый — у агентов есть несуществующие номера
`1-800-...`, их мы не переносили).

KB-001–005, 007, 009–014, 016–030, 032, 034, 036, 037, 039–041, 043, 046–061, 063, 070–075, 078–092, 096, 098, 099,
102–120.

`basis: general` (25 шт., общие знания о поддержке мобильной связи): KB-006, 008, 015, 031, 033, 035, 038, 042, 044,
045, 062, 064–069, 076, 077, 093–095, 097, 100, 101.

### Чего в KB нет
`kb/source/not_covered.yaml` / раздел в `kb/COVERAGE.md`: 13 тем — кибер-страховка, решения по кредиту/кредитному
лимиту, оплата своей картой в магазинах приложений, контент внутри сторонних игр/приложений, бизнес-телефония (cloud
PBX), MDM и developer API, отключения электричества, домашний интернет/стационарный телефон, accessibility, проблемы
с 911, юридические запросы, жалобы на сотрудников, магазины/вакансии, настройки AR/VR-гарнитур и других не-телефонов.
Большинство реально встречаются в корпусе. Для каждой темы указан `nearest_intent` — это hard negatives для порога
отказа. Темы, которые в v0 были «не в KB», а в v1 получили статьи (страховка, ремонт, аксессуары, утилизация,
приложения, облако, стриминг, IoT, кошелёк, родительский контроль), из списка убраны.

### Как править KB
1. Отредактировать `kb/source/<NN>_<intent>.yaml` (новый id — следующий свободный, сейчас `KB-121`; старые id не
   менять: на них ссылается dev-набор). Порядок id внутри файлов не важен, `kb.jsonl` сортируется при записи.
2. `PYTHONPATH=src python -c "from triage.retrieval import run_build_kb; run_build_kb()"` (или CLI `build-kb`).
3. `pytest tests/test_retrieval_kb.py` — тест проверяет, что `kb.jsonl` синхронизирован с YAML.
4. Перезапустить `eval-retrieval` и сравнить метрики.

## 5a. Таксономия v1 (P1, `status: proposed`)

KB и dev-набор размечены по **v1** (`version: 1`: 16 intent, новые `equipment`, `digital_services`, `security_fraud`,
`device_support/call_features`; удалён `number_porting`). Валидатор читает таксономию из `taxonomy_path` в
`configs/retrieval.yaml` (по умолчанию `configs/taxonomy.yaml`) и сверяет её `version` с `kb_taxonomy_version: 1`:
при несовпадении первая ошибка — «configs/taxonomy.yaml is v0, but the KB is labeled for v1».

* **До слияния с веткой P1** в этой ветке лежит v0, поэтому `run_build_kb()` падает с этой ошибкой. Собирать так:
  `run_build_kb(taxonomy_path="<путь к taxonomy.yaml v1>")`; тесты покрытия (2 шт.) пропускаются (`skip`) или
  запускаются с `TRIAGE_TAXONOMY_PATH=<путь к v1>`. **После слияния** v1 в `main` всё работает без аргументов.
* Перенос статей по `v0_to_v1` и по смыслу:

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

* Новые статьи (все `basis: corpus`): KB-103 батарея/перегрев, KB-104 Bluetooth, KB-105 конференц-связь/caller ID
  (`device_support`); KB-106 покупка/рассрочка/статус заказа, KB-107 покупка аксессуаров, KB-108 аксессуар не работает
  или не доставлен, KB-109 ремонт и гарантия, KB-110 страховка (покрытие, заявка, отмена), KB-111 trade-in и утилизация,
  KB-112 возврат и обмен (`equipment`); KB-113 стриминг тормозит / not authorized, KB-114 подписки (TV, Cloud DVR,
  игры, сторонние списания), KB-115 облако и бэкап, KB-116 IoT/умный дом, KB-117 приложения/геолокация, KB-118
  кошелёк, бесконтактная оплата, подарочные карты, KB-119 родительский контроль, фильтрация, VPN
  (`digital_services`); KB-120 фишинг и мошеннические сообщения (`security_fraud`).
* Если тимлид сольёт `lost_stolen` в `security_fraud`: поменять `intent` у KB-098–101 (`13_lost_stolen.yaml`) и метки
  dev-строк с `intent: lost_stolen` в `build_dev_set.py`, затем `build-kb` и пересборка dev — intent хранится в одном
  поле, больше ничего менять не нужно.

## 6. Dev-набор `data/eval/retrieval_dev.jsonl`

| Источник | n | Описание |
|---|---|---|
| `corpus`, answerable | 246 | реальные реплики клиентов (с контекстом ≤ 3 реплик), PII замаскированы, вручную сопоставлены со статьями |
| `paraphrase`, answerable | 120 | перефразы P4 «голосом клиента», по 1+ на статью для статей без корпусных примеров |
| `paraphrase_context` | 5 | короткие реплики («yes, still nothing»), смысл которых — в контексте |
| unanswerable (`relevant_kb_ids: []`) | 26 | 9 из корпуса + 17 перефраз на темы из `not_covered.yaml` |

* История: dev-001…263 — набор v0 (метки переведены на v1; 16 запросов, которые в v0 были «неотвечаемыми», в v1
  получили статьи — id не менялись); dev-264…397 — добавлены для v1 (98 реплик корпуса по новым sub-intent, из них 5 «неотвечаемых»;
  24 перефразы, 12 новых «неотвечаемых»).

* Формат: `{id, query, context[], intent, sub_intent, relevant_kb_ids[], answerable, source, conversation_id?, turn_idx?}`.
  В `relevant_kb_ids` может быть несколько допустимых статей (например, KB-001 и KB-003 для «нет сигнала, возможно авария»).
* Как собран: `eval_candidates.py` выбирает реплики по ключевым словам для каждого sub-intent (seed 42), маскирует
  PIN/телефоны/номера/имена; каждую реплику P4 прочитал и разметил вручную (нерелевантные выброшены), оставшиеся
  имена удалены вручную (`NAME_FIXES` в `build_dev_set.py`). Пересборка один в один:
  ```bash
  PYTHONPATH=src python -m triage.retrieval.eval_candidates --nrows 600000 --per-pattern 7 --seed 42 --out data/interim/retrieval_candidates.jsonl
  PYTHONPATH=src python -m triage.retrieval.build_dev_set --candidates data/interim/retrieval_candidates.jsonl --out data/eval/retrieval_dev.jsonl
  ```
* **Ограничения (говорить на защите честно):** (1) статьи и перефразы писал один человек — лексическое
  пересечение завышает BM25 на перефразах; на корпусных запросах метрики сопоставимы (R@5 0.963 vs 0.950), что
  немного успокаивает; (2) параметры (поля индекса, буст) выбраны на этом же dev — метрики dev оптимистичны;
  (3) разметка одним аннотатором, без κ; (4) по корпусу sub-intent распределены неравномерно (`sms_not_sent`,
  PUK, перенос номера в корпусе почти не встречаются — покрыты перефразами); (5) статьи v1 писались после чтения
  тех же реплик, что попали в dev (как и статьи v0), — это ещё один повод проверить всё на gold test.

### Как оценить retrieval на gold test от P1 (когда он появится)
1. Для каждого примера test с `intent != other` взять кандидатов: все статьи из `kb/COVERAGE.md` для его
   `intent/sub_intent` (`validate_kb(...)["coverage"]["<intent>/<sub_intent>"]`).
2. **Вручную** просмотреть: оставить в `relevant_kb_ids` только статьи, которые реально отвечают на реплику
   (иногда подходит статья соседнего sub-intent — добавить её); если ни одна не отвечает — `answerable: false`.
   Неинформативные реплики (подтверждения, «thanks») не включать.
3. Сохранить в `data/eval/retrieval_test.jsonl` в том же формате (`source: "gold_test"`).
4. Запустить с `overrides={"eval": {**cfg["eval"], "dev_path": "data/eval/retrieval_test.jsonl"}}` и записать отчёт со
   `split="test"` (в `write_report`). **На test ничего не подбирать** — только финальная конфигурация из dev.
5. Отдельно посчитать вариант с intent **от классификатора P2** (а не gold): `evaluate(r, examples, intents=<предсказания>)`.

## 7. Результаты BM25 (dev, локально, CPU)

| Вариант | R@1 | R@3 | R@5 | R@10 | MRR@10 | refusal AUROC | p95 |
|---|---|---|---|---|---|---|---|
| `bm25` | 0.760 | 0.930 | 0.960 | 0.981 | 0.848 | 0.781 | ~1 ms |
| `bm25_intent` (gold intent, буст 0.3) | 0.841 | 0.968 | 0.976 | 0.995 | 0.901 | 0.781 | ~1 ms |

Цель проекта Recall@5 ≥ 0.90 на dev достигнута уже BM25 (KB v1, 120 статей, dev 397). Новые intent ищутся хорошо:
R@5 `equipment` 1.000 (n = 52), `digital_services` 0.978 (45), `security_fraud` 0.909 (22). Слабее всего
`network_coverage` (R@5 0.857) и `roaming` (0.885); R@1 низкий у `roaming`, `network_coverage` (~0.5), `billing`,
`plan_change` (~0.65) — там несколько похожих статей. (Для сравнения, v0: KB 102, dev 263 — R@5 0.958, MRR 0.819.)

**Устойчивость к ошибкам intent** (`retrieval_bm25_intent_noise.json`: gold intent заменяется случайным неверным
с вероятностью p):

| p | 0 | 0.1 | 0.2 | 0.3 | 0.5 | без intent |
|---|---|---|---|---|---|---|
| R@5, мягкий буст 0.3 | 0.976 | 0.973 | 0.973 | 0.968 | 0.968 | 0.960 |
| R@5, жёсткий фильтр | 1.000 | 0.903 | 0.801 | 0.720 | 0.553 | 0.960 |

Вывод: жёсткий фильтр опасен (при 30% ошибок R@5 падает до 0.72), мягкий буст даже при 50% ошибок не хуже поиска
без intent. Поэтому по умолчанию `intent_filter.mode: boost`.

**Анализ ошибок BM25** (`reports/retrieval/bm25_dev_predictions.jsonl`, 89 из 371 запроса с промахом на R@1, 15 — вне топ-5):
1. *Длинные шумные реплики корпуса*: короткий ключевой сигнал («"no service"») тонет среди «account number»,
   «frustrating», «coverage» → наверх выходят KB-079/KB-071. Лечит dense/rerank.
2. *Синонимы без общих слов*: «gigs» ↔ data, «pay as you go / credit» ↔ prepaid top-up, «zero bars» ↔ no service,
   «network down» ↔ outage, «bought on amazon, will it work» ↔ compatibility. Лечит dense.
3. *Близкие статьи одного intent*: KB-055 (включить роуминг) vs KB-056 (тарифы/пассы) vs KB-060 (как сэкономить);
   KB-037/038/039 (оплата). Часто обе допустимы; R@1 страдает, R@3 — нет.
4. *Реплики без смысла вне контекста*: «it happens all the time» — контекст берётся только из реплик клиента и только
   для коротких сообщений (< 8 слов); полностью решить можно, учитывая intent классификатора (буст).
5. *Hard negatives для отказа*: «power outage» (→ KB-003), «cyber insurance» (→ KB-110 страховка телефона),
   «parental controls on my game console» (→ KB-119), «credit limit for a new phone» (→ KB-106) — BM25 даёт им
   высокий score. Нужен reranker и/или intent `other`.
6. *Новые темы v1*: вопросы о приватности без слов из статьи («app permissions and privacy policies» → KB-072 не в
   топ-10), «plan with more data for streaming» (→ находит стриминг, а нужен KB-046), общие «trouble with my apps».

## 8. Принятые решения (обоснование для защиты)

* **Представление статьи для индекса — `title + symptoms`** (`index_fields`). Симптомы написаны голосом клиента,
  как запросы. Шаги (steps) на dev **ухудшают** BM25 (R@5 0.960 → 0.927, MRR 0.848 → 0.795): в шагах много общих слов
  («restart», «settings», «app»), которые есть во всех статьях. Повтор полей (вес 2) и `sub_intents` эффекта не дали.
  Для dense это сравнивается в ноутбуке (`dense.index_fields`), для reranker по умолчанию title+symptoms+steps
  (cross-encoder читает пару целиком и выигрывает от содержания статьи).
* **Запрос**: реплика клиента; если в ней < 8 слов — плюс предыдущие реплики клиента из контекста (≤ 3 последних
  реплик диалога). Реплики агента не берём: это приветствия, верификация, шаблоны («Can you tell me more…»).
  На dev: без контекста R@5 0.951, с контекстом 0.960. Функция своя (`build_query`), а не `build_input` P2: тот
  добавляет реплики агента и маркер `[MSG]`, что для BM25 — шум.
* **BM25**: `rank-bm25` Okapi, k1 = 1.2, b = 0.75 (стандарт; k1 = 1.5 даёт +0.01, не стали подгонять), лёгкий
  суффиксный стемминг без зависимостей (+0.03–0.09 R@1), стоп-слова + слова-паразиты диалогов («hi», «calling»).
* **Dense-модель по умолчанию — `BAAI/bge-base-en-v1.5`**: английская, 110M параметров (быстро на CPU, ~10–50 ms на
  запрос), одна из лучших в своём размере на MTEB retrieval, не требует префиксов для документов. Альтернативы в
  ноутбуке: `bge-small-en-v1.5` (если CPU latency критична), `intfloat/e5-base-v2`. KB маленькая (120 статей) —
  эмбеддинги считаются при загрузке и кешируются в `data/cache/retrieval/`.
* **Hybrid — weighted RRF** (k = 60 по умолчанию, веса подбираются в ноутбуке). RRF не требует сопоставимых шкал
  BM25 и косинуса и устойчив. Отдельно считается калиброванный score (раздел 4).
* **Reranker — `BAAI/bge-reranker-base`**, переранжирует top-N (20) первого этапа; intent-приор применяется и до
  выбора кандидатов, и после реранжирования.
* **Intent — мягкий буст ×1.3** (см. таблицу шума). Режим `filter` оставлен для экспериментов.

## 9. Локальный запуск (CPU, без torch)

```bash
cd <repo>
# валидация и сборка KB -> kb/kb.jsonl, kb/COVERAGE.md (нужна таксономия v1, см. раздел 5a)
PYTHONPATH=src python -c "from triage.retrieval import run_build_kb; run_build_kb()"
PYTHONPATH=src python -c "from triage.retrieval import run_build_kb; run_build_kb(check_only=True)"   # только проверить kb.jsonl
# до слияния с веткой P1: run_build_kb(taxonomy_path='<worktree p1-data>/configs/taxonomy.yaml')
# оценка BM25 и BM25+intent на dev (+ симуляция ошибок intent) -> reports/metrics/retrieval_bm25*.json
PYTHONPATH=src python -c "from triage.retrieval import run_eval_retrieval; run_eval_retrieval(methods=['bm25'], noise_sweep=True)"
# поиск руками
PYTHONPATH=src python -c "from triage.retrieval import Retriever; from triage.utils import load_config; print(Retriever.load(load_config('retrieval')).search('my phone was stolen', k=3))"
# тесты (до слияния v1: TRIAGE_TAXONOMY_PATH=<путь к taxonomy.yaml v1>, иначе 2 теста покрытия будут skipped)
PYTHONPATH=src python -m pytest -p no:cacheprovider tests/test_retrieval_*.py
```

## 10. Colab по шагам (`notebooks/30_p4_retrieval_eval.ipynb`)

1. Открыть ноутбук в Colab, Runtime → T4 GPU. В ячейке параметров `BRANCH = "main"` (до мержа — `"feat/kb-retrieval"`).
2. (Опционально) добавить секрет `HF_TOKEN`. Разрешить доступ к Google Drive — туда пишется кеш эмбеддингов
   (`/content/drive/MyDrive/telecom-triage/retrieval/cache`) и копия zip с отчётами.
3. Run all (~10–15 мин). Ноутбук скачает bge-base, bge-small, e5-base-v2 и bge-reranker-base.
4. Скачается `p4_retrieval_reports.zip` (копия — на Drive). Что внутри и куда положить в репозиторий:
   * `reports/metrics/retrieval_{bm25,dense,hybrid}{,_intent}{,_rerank}.json`, `retrieval_best_hybrid*.json` → в `reports/metrics/` (коммитить);
   * `reports/retrieval/comparison_dev.csv`, `dense_models_dev.csv`, `intent_noise_dev.csv`, `refusal_dev.csv`,
     `latency.csv`, `errors_best_dev.csv`, `colab_summary.json`, `*_predictions.jsonl` → в `reports/retrieval/`;
   * `reports/figures/retrieval_*.png` → в `reports/figures/` (для презентации).
5. Последняя ячейка печатает строку «Вписать в configs/retrieval.yaml: {...}» — перенести `method`, `hybrid`,
   `intent_filter.boost`, `rerank` в конфиг. Если CPU p95 с reranker (таблица latency) > ~250 ms — в демо
   `rerank.enabled: false` или `top_n` меньше, либо `dense.model: BAAI/bge-small-en-v1.5`.
6. Передать P5 значение `suggested_threshold` для выбранного метода (таблица раздела 6) — стартовое значение для
   `configs/generation.yaml → refusal.min_retrieval_score`; финально P5 калибрует на своём eval.

Ожидания (гипотеза, не измерено): dense лучше BM25 на перефразах и синонимах, hybrid ≥ обоих, reranker поднимает
R@1 и AUROC отказа. Если reranker ухудшит R@1 — значит, длинный текст статьи мешает: попробовать
`rerank.index_fields: {title: 1, symptoms: 1}`.

## 11. Зависимости

Новых зависимостей нет — всё уже в `requirements.txt`:
* локально / BM25: `rank-bm25`, `numpy`, `pyyaml`, `pydantic`; для `eval_candidates.py` — `pandas`;
* dense / reranker (Colab, демо): `sentence-transformers`, `torch` (импорт ленивый, без них — откат на BM25);
* ноутбук: `matplotlib` (в Colab предустановлен; в `requirements.txt` его нет — нужен только для графиков).

## 12. CLI-хуки (подключает P1 в `src/triage/cli.py`)

| Команда | Функция | Аргументы |
|---|---|---|
| `build-kb` | `triage.retrieval.run_build_kb(config_name="retrieval", check_only=False, strict=True, taxonomy_path=None)` | `--check` → `check_only=True`; `--taxonomy PATH` (необязательно) |
| `eval-retrieval` | `triage.retrieval.run_eval_retrieval(config_name="retrieval", methods=None, intent_modes=("none", "gold"), rerank=None, overrides=None, noise_sweep=False, write=True)` | `--methods bm25 hybrid`, `--rerank/--no-rerank`, `--noise` |

```python
# пример для cli.py
elif args.command == "build-kb":
    from triage.retrieval import run_build_kb
    run_build_kb(check_only=getattr(args, "check", False))
elif args.command == "eval-retrieval":
    from triage.retrieval import run_eval_retrieval
    run_eval_retrieval(methods=getattr(args, "methods", None), noise_sweep=getattr(args, "noise", False))
```
`run_build_kb` бросает `ValueError` при ошибках валидации (удобно для CI). Без dense-зависимостей
`eval-retrieval --methods hybrid` честно откатится на BM25 (в имени файла будет `bm25`).

## 13. Контракты

Не менялись. `KBArticle`/`ArticleHit` используются как есть, `kb/kb.jsonl` по схеме. Предложения (не обязательны):
* в `pipeline.py` передавать в `search` intent только при уверенном классификаторе (≥ 0.5);
* в `TriageResult.latency_ms` писать ключ `retrieval`.

## 14. Открытые вопросы

1. Метод по умолчанию и порог отказа — после Colab-прогона (сейчас `bm25`, порог `null`).
2. Таксономия v1 пока `status: proposed`. Если на CP1 её изменят — поправить `sub_intents` в YAML (валидатор
   подскажет), метки в `build_dev_set.py`, пересобрать KB и dev. Спорные места разметки: KB-092 (блокировка спама —
   `security_fraud/spam_scam`, хотя «call blocking» упомянут в `call_features`); KB-030 (мошеннические списания —
   `security_fraud`, а не `billing`); Bluetooth-колонки/наушники — проблема сопряжения (`device_support/settings`) или
   аксессуар (`equipment/accessories`): в dev такие запросы помечены `settings` с обеими статьями в relevant.
3. Нужен ли второй аннотатор на часть dev (κ) — по времени.
4. Dev-набор пересекается по `conversation_id` с корпусом, из которого P1 сэмплирует train/test. Для retrieval это не
   утечка (модель не обучается), но gold-test-диалоги лучше не добавлять в dev.
5. Можно дописать в симптомы синонимы из анализа ошибок («gigs», «pay as you go», «zero bars»), но это подгонка под
   dev — делать только с последующей проверкой на gold test.

## 15. Следующие шаги для человека

1. Прогнать Colab-ноутбук, закоммитить отчёты, обновить `configs/retrieval.yaml` (метод, веса, буст, reranker).
2. Сообщить P5 порог отказа и метод; вместе прогнать `eval-generation` с `retriever: p4`.
3. Когда появится gold test (CP1/CP2) — построить `data/eval/retrieval_test.jsonl` (раздел 6) и посчитать финальные
   метрики, включая вариант с intent от классификатора P2.
4. Слайд для презентации: таблица сравнения методов, график шума intent, график score «есть ответ / нет ответа»,
   2–3 примера ошибок из раздела 7.
