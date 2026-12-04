# EDA корпуса `talkmap/telecom-conversation-corpus`

Автор: P1 (Data Lead). Воспроизведение: `python -m triage.data.eda` (таблицы `reports/figures/eda_*.csv`, сводка `reports/figures/eda_summary.json`), графики — `notebooks/00_p1_eda.ipynb` (рисует PNG по таблицам; matplotlib есть в Colab). Ручное чтение — `triage.data.eda.print_dialogs(n, seed)`.

## 1. Что в датасете

| Файл | Диалогов | Реплик | Что внутри |
|---|---|---|---|
| `telecom_200k.csv` (715 MB) | **220 091** (а не 200k, как в карточке) | 3 604 550 | основной корпус, темы самые разные |
| `telecom_corpus_supplimental.csv` (23 MB) | 8 323 | 122 149 | почти только **отмена услуги** (96% первых реплик клиента — «I'm calling to cancel my mobile service»; причины: дорого, плохое покрытие, оффер Mint Mobile) + удерживающие офферы агента. Отдельных conversation_id с основным файлом нет. В выборку **не берём**: в основном корпусе отмен достаточно, а шаблонный текст исказил бы распределение |

Колонки: `conversation_id`, `speaker` (`agent`/`client`), `date_time` (ISO, сентябрь–декабрь 2023), `text`. Разметки нет, язык английский, оператор вымышленный («Union Mobile»). Каждый диалог в файле идёт одним блоком.

Агрегаты по всему основному файлу (`eda_summary.json → corpus`):
- реплик в диалоге: медиана 15, среднее 16.4, 5%–95%: 10–24, максимум 185 (такие «длинные» диалоги — склейки/зацикливания генератора);
- агент 53% реплик, клиент 47%; диалог начинает агент в 89.5% случаев;
- длина: клиент — медиана 58 символов (11 слов), 95-й перцентиль 175; агент — медиана 154, но бывают реплики до 13 тыс. символов;
- пустых текстов: 40 из 3.6 млн.

## 2. Качество текста (выборка 20 000 диалогов, 154 тыс. реплик клиента)

- **Шаблонность.** Лишь ~70% реплик клиента уникальны. Топ дубликатов: «Sure, my account PIN is 1234.» (2.2 тыс. раз на 20k диалогов), «Sure, my account number is 1234567890.», «Yes, please.», «No, that's all for now. Thanks again.» (`eda_top_duplicate_client_turns.csv`).
- **Шум генерации:** обрезанные и «склеенные» слова («I'mm», «doesn doesn't», «Let'm going to»), повторы, оборванные реплики (~1.5% без финальной пунктуации), заглушки «[insert email address]», «(provides PIN)». В части реплик агента склеены реплики обеих сторон (агент «отвечает за клиента»). Агенты иногда противоречат себе.
- **Ремарки** «(sighs)», «*frustrated*», «(in a rude tone)» — в 5.5% реплик клиента. Полезны для sentiment, оставляем.
- **PII.** Синтетические, но реалистичные: PIN (1234/5678), номера счёта, телефоны 555-…, адреса «123 Main Street», email, последние цифры карты/SSN, имена. После `mask_pii` изменилось ~10% реплик клиента. Маски: `<PIN> <PHONE> <ID> <CARD> <SSN> <EMAIL> <ADDRESS> <NAME>`; суммы (`$45.99`), объёмы (`10GB`), годы и модели устройств сохраняются.
- **Структура диалога** типовая: приветствие → проблема клиента → идентификация (PIN/номер, часто несколько неудачных попыток) → уточнения/«I've tried that already» → решение или эскалация, часто с **апселлом** (агент предлагает тариф/подписку, клиент соглашается) → прощание.

### Категории реплик клиента (фильтр информативности, `eda_turn_categories.csv`)

| категория | доля | что это |
|---|---|---|
| informative | 44.8% | проблема, запрос, вопрос |
| filler | 22.4% | «Yes, I've tried that already», «That sounds great.» |
| courtesy | 18.2% | приветствия, спасибо, прощание (источник класса `other`) |
| too_short | 7.5% | < 15 символов или < 4 слов |
| identification | 6.6% | только PIN / номер / имя / адрес |
| stage_direction | 0.6% | «(hangs up)», «*sighs*» |

В 98.9% диалогов есть хотя бы одна информативная реплика, в среднем 3.5 на диалог.

## 3. Темы: ручное чтение + keyword-предразметка

**Ручное чтение.** Я прочитал ~300 случайных диалогов (первые реплики клиента полностью, у части — весь диалог). Главный вывод: **корпус гораздо шире классического телеком-саппорта.** Генератор явно шёл по длинному списку тем (сотни «продуктов»: VPN, IoT data plans, cloud backup, VR headset, phone cooling pads, device insurance, gift cards, language translation services ...). Классические темы v0 (сеть, звонки, данные, счёт, роуминг, SIM) — это примерно 40% диалогов. Остальное:
- **цифровые сервисы** (стриминг/ТВ, облако и бэкап, IoT и умный дом, приложения, мобильные платежи и подарочные карты, VPN/антивирус/родительский контроль) — около четверти диалогов;
- **оборудование** (аксессуары, ремонт и гарантия, страховка устройства, trade-in/возврат, покупка/апгрейд устройства) — около 15%;
- **безопасность** (спам-звонки, взлом, подозрительная активность, приватность) — 3–5%.

Примеры реальных первых реплик: «I'm calling about my Cloud Backup for IoT Devices... the backup process keeps failing», «I'm calling to report a safety issue with my power bank. It's been overheating», «I dropped my phone and the screen is cracked. I'd like to schedule a repair», «I've been getting a lot of spam calls lately», «I'm calling about my international data roaming packs. I'm planning a trip abroad».

**Keyword-предразметка** (`src/triage/data/prelabel.py`, ~60 правил, порядок важен). Ручная проверка 80 первых реплик: правило срабатывает в 91% случаев, intent верный в ~84% из них. Для стратификации этого достаточно, для обучения — нет.

Распределение тем по первой информативной реплике диалога (`eda_prelabel_intents.csv`, 20k диалогов):

| intent (v1) | доля диалогов |
|---|---|
| digital_services | 25.7% |
| equipment | 16.4% |
| plan_change | 8.0% |
| device_support | 7.8% |
| roaming | 7.4% |
| mobile_data | 6.3% |
| billing | 4.6% |
| security_fraud | 3.0% |
| account | 2.7% |
| messaging | 1.8% |
| network_coverage | 1.7% |
| payment | 1.7% |
| call_quality | 1.0% |
| lost_stolen | 0.6% |
| sim_esim | 0.1% |
| (не распознано) | 11.4% |

Поиск редких тем по всем информативным репликам (20k диалогов): **eSIM — 0, PUK — 0, перенос номера — фактически 0** (все 65 диалогов со словом «port» — про разъём зарядки), APN — 0.1% диалогов, MMS — 0.06%. SIM-карта упоминается в 1.2% диалогов, но в основном это «international/global SIM» для поездок.

Частые n-граммы клиента (`eda_client_bigrams.csv`, `eda_client_trigrams.csv`) — шаблонные зачины: «i'm calling about my», «i'm having some issues with my», «can you help me», «it's really frustrating». Модель легко выучит такие шаблоны; тема почти всегда — существительное после «about my / issues with my».

## 4. Таксономия v1 (предложение; `configs/taxonomy.yaml`, `status: proposed`)

Принцип: имена v0 сохраняем (код P2–P5 продолжает работать), меняем только то, что требуют данные.

| Изменение | Почему |
|---|---|
| **+ `equipment`**: `purchase_upgrade`, `accessories`, `repair_warranty`, `insurance_claim`, `trade_in_return` | ~16% диалогов не ложатся ни в один intent v0 |
| **+ `digital_services`**: `streaming_tv`, `cloud_storage`, `iot_smart_home`, `apps_issue`, `mobile_payments`, `security_services` | ~25% диалогов, самый большой кластер |
| **+ `security_fraud`**: `spam_scam`, `account_compromised`, `privacy_concern` | 3–5% диалогов; по смыслу и SLA отличается от `lost_stolen` |
| **− `number_porting`** | 0 примеров в корпусе. Маппинг: `port_out → account/cancellation`, `port_in → plan_change/plan_info` |
| `sim_esim`: только `activation`, `replacement` | PUK и eSIM в корпусе нет. `puk_locked → replacement`, `esim_transfer → activation` |
| `device_support`: **+ `call_features`** | переадресация, ожидание вызова, caller ID, Wi-Fi calling — ~500 информативных реплик на 20k диалогов (больше, чем `call_quality`), раньше некуда было отнести |
| `other`: **+ `unclear`** | жалобы без темы («This is ridiculous, I've been transferred three times») — это не «спасибо» и не off-topic |

Итого **16 intent** и **55 sub-intent** (было 14 / 45). В задаче ориентир «10–15 intent»: если нужно ровно 15, проще всего слить `lost_stolen` в `security_fraud` (sub-intent `lost_stolen`) — решение за тимлидом, в коде это одна правка конфига.

**Что это значит для других участников** (подробно — в handoff):
- P3: в `configs/routing.yaml` нужны очереди для `equipment`, `digital_services`, `security_fraud` и удалить `number_porting` (иначе упадёт тест «у каждого intent есть очередь»);
- P4: статьи KB с `intent: number_porting` и sub-intent `puk_locked`/`esim_transfer` перевести по маппингу; добавить статьи для трёх новых intent (иначе на ~45% обращений retrieval будет отказывать);
- P2/P5: читают `taxonomy["intents"]` — формат не менялся.

## 5. Сэмпл для разметки (`data/processed/unlabeled_sample.jsonl`)

`python -m triage.data.sample` (`run_sample`):
1. пул кандидатов — 100 000 случайных диалогов (seed 42), обрабатываются чанками по 20k (пик памяти < 2 GB), кеш `data/interim/candidates.parquet`;
2. все реплики клиента: нормализация → `mask_pii` → `turn_category` → предразметка; реплике без ключевых слов достаётся тема диалога (`pre_label_source = conversation`);
3. **gold-кандидаты** — 600 реплик, **по одной из 600 разных диалогов** (больше разнообразия в тесте), стратификация по предразметке с полом 20 на класс; 36 из них — courtesy для `other`;
4. **silver** — 3900 реплик из **1900 других диалогов** (1–3 реплики на диалог, в среднем 2), стратификация с полом ~150 реплик на класс; 6% — courtesy для `other`;
5. контекст — до 3 предыдущих реплик (любой спикер), длинные реплики агента обрезаны до 400 символов.

Итог: 4500 реплик из 2500 диалогов; gold и silver не пересекаются по `conversation_id` (проверено тестом).

| pre_label | gold | silver |
|---|---|---|
| digital_services | 116 | 752 |
| equipment | 73 | 466 |
| plan_change | 56 | 379 |
| other | 56 | 326 |
| device_support | 41 | 284 |
| mobile_data | 30 | 202 |
| roaming | 27 | 186 |
| security_fraud | 20 | 145 |
| account | 20 | 143 |
| network_coverage | 20 | 137 |
| billing | 21 | 136 |
| unknown | 20 | 134 |
| call_quality | 20 | 132 |
| lost_stolen | 20 | 130 |
| payment | 20 | 125 |
| messaging | 20 | 119 |
| sim_esim | 20 | 104 |

(Это предразметка, реальные классы определит LLM, а для gold — люди. Тест стратифицирован, а не «естественный»: иначе в 600 примерах было бы 1–3 примера `sim_esim`. Метрика — macro-F1, поэтому так честнее.)

## 6. Выводы и ограничения

1. Данные **синтетические и шаблонные**: высокие метрики на них не гарантируют качества на живых обращениях. Проверять на вручную написанных примерах (см. CLAUDE.md, риски).
2. Тема в большинстве диалогов задаётся **первой репликой** клиента; дальше идут уточнения и апселл. Поэтому контекст важен для коротких реплик, а сами классы сильно связаны с шаблонами «calling about my X».
3. Длинный хвост «продуктов» (VR, cooling pads, translation services) мы не разворачиваем в отдельные классы — они собраны в `equipment` и `digital_services`. Внутри них sub-intent будут шумнее, чем в классических телеком-классах.
4. Редкие классы v0 (`sim_esim`, `lost_stolen`, `call_quality`, `messaging`) в корпусе встречаются в 0.1–2% диалогов; в выборке они искусственно подняты до ~100–150 примеров. Sub-intent с < 15 примерами после silver-разметки предлагаю слить (решаем на CP1 по фактическим данным).
5. Urgency `critical` в корпусе редкий (кражи, мошенничество, полная потеря связи), класс будет маленьким.
