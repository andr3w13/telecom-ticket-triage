# Гайдлайны разметки

Владельцы: P1 (единица разметки, intent / sub-intent, процесс gold), P3 (NER, urgency, sentiment — подробно в `docs/guidelines_ner_urgency.md`).
Таксономия: `configs/taxonomy.yaml` (v1, статус `proposed` до утверждения на CP1). Эти же правила зашиты в промпт LLM-разметки (`src/triage/labeling/prompt.py`), поэтому silver и gold размечаются по одним правилам. Если меняете правило здесь, поменяйте промпт и поднимите `prompt_version` в `configs/labeling.yaml`.

Примеры ниже взяты из корпуса (иногда сокращены, PII замаскированы). Опечатки и «склеенные» слова в корпусе — норма, не исправляем их.

---

## 1. Что размечаем

**Единица разметки — одна реплика клиента** (`text`) вместе с контекстом: до 3 предыдущих реплик (`context`, любой спикер). Контекст нужен, чтобы понять короткие ответы, но метки ставим **реплике**.

- Тему (intent) берём из реплики, а если в ней темы нет (ответ на уточняющий вопрос), то из контекста: «I'm using a Samsung Galaxy S21» после «my hotspot keeps disconnecting» → `device_support/hotspot`.
- Если клиент соглашается на предложение агента или спрашивает о нём, тема — это предмет предложения: агент предлагает «Premium Data Plan», клиент: «Yes, that sounds great» → `plan_change/switch_plan`.
- Если в реплике две темы, берём ту, **что требует действия сейчас**; при равенстве — первую названную. «I've been charged for things I didn't do... I want to cancel» → если главное — отмена, то `account/account_management`.
- В выборку не попадают реплики только с идентификацией («Sure, my account PIN is <PIN>»), короткие «Yes, please.» / «(sighs) Fine.» — их отсеивает фильтр (`turn_category`). Небольшая доля благодарностей/прощаний оставлена специально для класса `other`.
- Маски `<PIN>`, `<PHONE>`, `<ID>`, `<NAME>`, `<EMAIL>`, `<ADDRESS>`, `<CARD>` — это скрытые персональные данные, сущностями они не являются.
- Ремарки в скобках «(sighs)», «*frustrated*» — часть текста; они помогают определить sentiment.

## 2. Intent / sub-intent

> **Ревизия 1.1 (08.12):** редкие sub-intent объединены, всего 47. Старые имена (`upgrade`, `cancellation`, `voicemail`, ...) не используйте; соответствие — в `configs/taxonomy.yaml`, блок `v1_merges`.

| intent | о чём | sub-intents |
|---|---|---|
| `network_coverage` | есть ли сеть в месте | `no_signal`, `weak_signal_area`, `outage` |
| `call_quality` | голосовые звонки | `dropped_calls`, `poor_audio`, `cannot_call` |
| `mobile_data` | мобильный интернет, расход данных | `no_internet` (в т.ч. APN), `slow_speed`, `data_limit` |
| `messaging` | SMS/MMS | `sms_not_sent` (в т.ч. MMS), `sms_not_received` |
| `billing` | счёт и начисления | `unexpected_charge`, `bill_explanation`, `refund` |
| `payment` | внесение денег | `payment_failed`, `payment_setup` (автоплатёж, пополнение предоплаты) |
| `plan_change` | тарифы, пакеты, акции | `switch_plan` (переход на тариф больше или меньше), `add_on`, `plan_info` |
| `roaming` | связь за границей | `activate_roaming`, `roaming_not_working`, `roaming_charges` |
| `sim_esim` | сама SIM/eSIM | `activation`, `replacement` |
| `account` | администрирование аккаунта | `access_pin`, `account_management` (личные данные, владелец и пользователи, отмена услуги) |
| `device_support` | настройки телефона/планшета | `settings` (в т.ч. настройка нового телефона), `hotspot`, `call_features` (в т.ч. голосовая почта) |
| `equipment` (новый) | физические товары | `purchase_upgrade`, `accessories`, `repair_warranty`, `insurance_claim`, `trade_in_return` |
| `digital_services` (новый) | цифровые подписки и сервисы | `streaming_tv`, `cloud_storage`, `iot_smart_home`, `apps_issue`, `mobile_payments`, `security_services` |
| `security_fraud` (новый) | угрозы и приватность | `spam_scam`, `account_compromised`, `privacy_concern` |
| `lost_stolen` | потеря/кража устройства или SIM | `block_sim`, `device_blocking` |
| `other` | не запрос в поддержку | `thanks`, `off_topic` (приветствие без запроса, не про связь, тема неясна) |

Однострочные определения каждого sub-intent — в `configs/taxonomy.yaml → sub_intent_descriptions`.

### Примеры из корпуса

- `network_coverage/no_signal`: «Yeah, I'm not getting any signal at all. I've tried restarting my phone...»; `outage`: «Okay, let me check. (pause) Yeah, it looks like there's an outage in my area.»; `weak_signal_area`: «Hi, I'm calling about my mobile hotspot. I signal strength is really weak...» (тут сигнал — суть жалобы).
- `call_quality/dropped_calls`: «I've been experiencing dropped calls, poor reception, and data connectivity problems.» (первая названная проблема — звонки); `cannot_call`: «I'm not able to make or receive calls and my data isn't working».
- `mobile_data/slow_speed`: «I'm not getting the data speeds that I'm supposed to be getting. It's really slow»; `data_limit`: «I've received notifications that I've exceeded my limit»; `no_internet`: «I'm having trouble connecting to the internet on my phone».
- `messaging/sms_not_received`: «I'm not receiving notifications for messages I've received»; `sms_not_sent` (MMS): «I'm having trouble sharing my photos with others... the file size exceeds the maximum».
- `billing/unexpected_charge`: «I'm calling about some unauthorized charges on my bill. I didn't sign up for any music streaming»; `bill_explanation`: «I received it yesterday, but I'm not sure how to interpret the charges»; `refund`: «Can I get a refund for the extra fee?».
- `payment/payment_setup`: «I need help setting up automatic payments for my bill»; `payment_failed`: «every time I enter my payment information ... the website keeps...».
- `plan_change/switch_plan`: «I'm currently on the 1GB plan, but I think I need to upgrade»; `plan_info`: «I'm calling to inquire about any discounts or promotions available for 5G plans»; `add_on`: «Yes, I want to add international calling to my plan».
- `roaming/activate_roaming`: «I'm going to be traveling abroad soon and I want to make sure I have the best plan»; `roaming_not_working`: «I've been trying to use my phone abroad and it's not working»; `roaming_charges`: «I've been using my phone to navigate... I'm experiencing some unexpected or excessive charges» (клиент за границей).
- `sim_esim/replacement`: «My current SIM seems to be malfunctioning», «it says "Invalid SIM card"»; `activation`: «I need to activate a new SIM».
- `account/access_pin`: «I'm having trouble accessing my account online... my password is incorrect»; `account_management`: «I'm calling to cancel my mobile service. It's just too expensive for me.», «I need some help managing the accounts on my family plan» (добавить/убрать пользователя).
- `device_support/settings`: «my smartwatch... I can't seem to connect it to my phone» (сопряжение), «I just got a new smartphone and I'm not sure how to use some of the features» (настройка нового телефона); `call_features`: «I'm having some issues with my call forwarding», «it just says "Welcome to Union Mobile" and then hangs up» (голосовая почта).
- `equipment/repair_warranty`: «I dropped my phone and the screen is cracked. I'd like to schedule a repair»; `insurance_claim`: «I need help with completing my insurance claim form»; `accessories`: «my power bank... it's been overheating»; `trade_in_return`: «I'm calling about the status of my trade-in request»; `purchase_upgrade`: «I need to upgrade my device. My current phone is a few years old».
- `digital_services/streaming_tv`: «I'm not getting the channels that I'm supposed to have according to my plan»; `cloud_storage`: «the backup process keeps failing»; `iot_smart_home`: «I'm having trouble connecting my IoT devices to Wi-Fi»; `apps_issue`: «Instagram and Facebook on my tablet keep crashing»; `mobile_payments`: «I'm having some trouble redeeming my digital gift card»; `security_services`: «I'm calling about my Mobile VPN. I want to make sure it's configured properly».
- `security_fraud/spam_scam`: «I've been getting a lot of spam calls lately»; `account_compromised`: «I suspect my device or account has been compromised... charges that I didn't recognize»; `privacy_concern`: «I want to know if my personal information is being shared».
- `lost_stolen/block_sim`: «I need a replacement SIM card. Mine was stolen last night.»; `device_blocking`: «report a lost or stolen device and request assistance with remotely blocking data usage».
- `other/thanks`: «No, that's all for now. Thank you so much for your help, Diana.»; `off_topic`: «This is ridiculous! I can't believe I'm being treated like this!» (нет темы ни в реплике, ни в контексте).

### Пограничные случаи (как решаем)

| Случай | Решение |
|---|---|
| Сопряжение часов/наушников/колонки с телефоном | `device_support/settings` |
| Аксессуар/устройство сломалось, не заряжается, перегревается | `equipment/repair_warranty` (если вопрос о ремонте/гарантии) или `equipment/accessories` (если вопрос о самом аксессуаре) |
| Фитнес-браслет «не считает шаги», приложение здоровья | `digital_services/apps_issue` |
| Умный дом, IoT-платформа, IoT-тариф | `digital_services/iot_smart_home` (IoT-тариф и его биллинг — тоже сюда, если тема — IoT) |
| VPN, антивирус, родительский контроль как **услуга** | `digital_services/security_services` |
| Спам, взлом, «боюсь за данные» как **инцидент/опасение** | `security_fraud` |
| Международные звонки **из дома** (пакет, тариф) | `plan_change/add_on`; за границей — `roaming` |
| Международная/глобальная SIM для поездки | `roaming/activate_roaming` |
| Мобильный хотспот как тариф («Mobile Hotspot Plan», скорость) | по сути проблемы: скорость → `mobile_data/slow_speed`, настройка → `device_support/hotspot` |
| «Мой баланс», «сколько я должен» | `billing/bill_explanation`; пополнение предоплаты — `payment/payment_setup` |
| Отмена из-за плохого покрытия | `account/account_management` (действие, которого хочет клиент) |
| Жалоба на поддержку без темы («I've been transferred three times») | тема из контекста; если её нет — `other/off_topic` |
| Перенос номера (port in / port out) | в корпусе почти нет; port out → `account/account_management`, port in → `plan_change/plan_info` |
| PUK, «SIM locked», eSIM | `sim_esim/replacement` (PUK, блокировка) / `sim_esim/activation` (eSIM) |

## 3. Sentiment

Используем правило P3 (`docs/guidelines_ner_urgency.md`, §5), без изменений:
- `negative` — клиент жалуется на проблему, которая его затрагивает (даже вежливо), или выражает раздражение, тревогу, сарказм. «Hi, I'm having some trouble with my voicemail... It's really frustrating» → `negative`; вежливое «Hi, I'm having trouble pairing my device, can you help?» → тоже `negative` (сообщает о поломке).
- `neutral` — вопрос, просьба, ответ на уточнение, факт без жалобы: «Can you tell me more about the trade-in process?», «It's an iPhone 12 Pro».
- `positive` — благодарность, удовлетворение: «Wow, thank you so much! That's great customer service.»
- Смешанное «thanks, but it still doesn't work» → `negative` (решает то, что требует действия).

Следствие: `negative` будет самым частым классом среди проблемных реплик — это ожидаемо (см. обоснование P3 про `negative_bump` в маршрутизации).

## 4. Urgency

Определения, сигналы и порядок решения — **как в `docs/guidelines_ner_urgency.md`, §4** (P3). Кратко:
1. `critical` — кража/потеря устройства, мошенничество/взлом, экстренный случай, полная потеря всей связи, повторное обращение + явное раздражение;
2. `high` — не работает основная услуга (звонки, данные, SMS, SIM, оплата, роуминг за границей), спор о деньгах / неожиданное списание (≥ $100 — минимум high), повторное обращение без раздражения, «urgent/asap»;
3. `medium` — деградация или есть обходной путь; не работает второстепенная функция (voicemail, hotspot, MMS, приложение, аксессуар); действие с аккаунтом (отмена, смена владельца);
4. `low` — вопрос, информация, всё работает; `other` всегда `low`.

Urgency — про проблему **всего диалога**: ответ «It's an iPhone 12» после «no service at all» получает `critical`.

Уточнения для новых intent v1 (согласовать с P3): проблемы `equipment`/`digital_services` обычно `medium` (второстепенная функция, есть обходной путь), вопросы о них — `low`; `security_fraud/spam_scam` — `medium`, `account_compromised` — `critical`, `privacy_concern` без инцидента — `low`.

## 5. NER

Полностью по `docs/guidelines_ner_urgency.md`, §1–3 (P3): типы `SERVICE`, `DEVICE`, `TIME_PERIOD`, `LOCATION`, `AMOUNT`, `NETWORK_TECH`, `PLAN`; без притяжательных, артиклей и предлогов; без вложенных сущностей; PII и общие слова не размечаем.

В листах разметки сущности записываются в одну ячейку: `DEVICE: iPhone 12 Pro | TIME_PERIOD: yesterday | LOCATION: Japan`. Текст сущности должен **дословно** встречаться в реплике; позиции (start/end) считает код. Если одна и та же сущность встречается дважды, напишите её дважды.

## 6. Процесс gold-разметки

1. После silver-разметки интегратор запускает экспорт: `data/annotation/batch_<1..5>.csv` (по одному на человека, ~150 строк).
2. Откройте свой лист в Google Sheets / Excel (UTF-8). Колонки `intent`, `sub_intent`, `sentiment`, `urgency`, `entities` **предзаполнены ответом LLM** — проверьте и исправьте. Колонки `llm_*` не трогайте (это копия для сравнения). В `comment` — сомнения, в `done` поставьте `1`.
3. Строки с непустым `pair` (например `2-4`) размечают два человека **независимо**, не обсуждая — по ним считается Cohen's κ. Не советуйтесь по этим строкам до сдачи листа.
4. Не подглядывайте в `pre_label`, не меняйте `id` и `text`. Сохраните как CSV (UTF-8) с тем же именем.
5. Интегратор запускает импорт: проверка значений, κ, `data/annotation/disagreements.csv`. Тимлид заполняет `data/annotation/adjudication.csv` (колонки `id,intent,sub_intent,sentiment,urgency,entities`, пустая ячейка = оставить), и импорт запускается ещё раз → `data/processed/gold.jsonl`.
6. Спорные случаи с решением дописываем в таблицу «Пограничные случаи» выше.

Время: ~150 строк ≈ 2–2.5 часа на человека (проверка готовой разметки быстрее, чем разметка с нуля).

**Оговорка для защиты:** предзаполнение LLM-метками ускоряет работу, но «якорит» людей на ответе модели, поэтому κ и согласие LLM с gold получаются оптимистичными. Если есть время, перегенерируйте листы с `blind_overlap=True` (строки пересечения без предзаполнения) — тогда κ честнее.
