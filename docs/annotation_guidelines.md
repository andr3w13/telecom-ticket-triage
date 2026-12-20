# Гайдлайны разметки

Если вы размечаете gold-лист, начните с [§6](#6-процесс-gold-разметки): там написано, что делать с файлом. Разделы 1–5 объясняют, какую метку ставить, к ним удобно возвращаться по ходу работы.

Кто отвечает за правила: P1 (что размечаем, intent и sub-intent, процесс gold) и P3 (NER, urgency, sentiment, подробно в `docs/guidelines_ner_urgency.md`). Список классов лежит в `configs/taxonomy.yaml` (v1, ревизия 1.1). Те же правила зашиты в промпт LLM-разметки (`src/triage/labeling/prompt.py`), так что silver и gold размечаются одинаково. Если меняете правило здесь, поменяйте и промпт, а в `configs/labeling.yaml` поднимите `prompt_version`.

Примеры взяты из корпуса. Иногда они сокращены, персональные данные замаскированы. В корпусе много опечаток и слипшихся слов, исправлять их не нужно.

---

## 1. Что размечаем

Размечаем одну реплику клиента (колонка `text`). Над ней в колонке `context` показаны до трёх предыдущих реплик, от агента или клиента. Контекст помогает понять короткие ответы, но метки ставятся реплике.

- Тему берём из самой реплики. Если в реплике темы нет (клиент просто отвечает на уточняющий вопрос), берём её из контекста. Например, клиент написал «my hotspot keeps disconnecting», агент спросил про телефон, клиент ответил «I'm using a Samsung Galaxy S21». Эта реплика получает `device_support/hotspot`.
- Если клиент соглашается на предложение агента или спрашивает о нём, тема определяется тем, что предложили. Агент предлагает «Premium Data Plan», клиент отвечает «Yes, that sounds great» → `plan_change/switch_plan`.
- Если в реплике две темы, выбираем ту, с которой нужно что-то делать прямо сейчас. Если они равноценны, берём ту, что названа первой. В «I've been charged for things I didn't do... I want to cancel» главное — отмена, значит `account/account_management`.
- Реплики, где клиент только называет данные («Sure, my account PIN is <PIN>»), и короткие «Yes, please.» или «(sighs) Fine.» в выборку не попадают, их отсеял фильтр. Немного благодарностей и прощаний мы оставили нарочно, чтобы у класса `other` были примеры.
- `<PIN>`, `<PHONE>`, `<ID>`, `<NAME>`, `<EMAIL>`, `<ADDRESS>`, `<CARD>` — это скрытые персональные данные. Сущностями их не считаем.
- Ремарки вроде «(sighs)» или «*frustrated*» считаются частью текста. По ним удобно определять sentiment.

## 2. Intent и sub-intent

> Ревизия 1.1 (08.12): редкие sub-intent слиты с соседними, всего их теперь 47. Старые названия (`upgrade`, `cancellation`, `voicemail` и другие) больше не используем. Какое старое название во что превратилось, видно в `configs/taxonomy.yaml`, блок `v1_merges`.

| intent | о чём | sub-intent |
|---|---|---|
| `network_coverage` | есть ли сеть в этом месте | `no_signal`, `weak_signal_area`, `outage` |
| `call_quality` | голосовые звонки | `dropped_calls`, `poor_audio`, `cannot_call` |
| `mobile_data` | мобильный интернет и расход трафика | `no_internet` (сюда же APN), `slow_speed`, `data_limit` |
| `messaging` | SMS и MMS | `sms_not_sent` (сюда же MMS), `sms_not_received` |
| `billing` | счёт и начисления | `unexpected_charge`, `bill_explanation`, `refund` |
| `payment` | как клиент платит | `payment_failed`, `payment_setup` (автоплатёж, пополнение предоплаты) |
| `plan_change` | тарифы, пакеты, акции | `switch_plan` (переход на тариф больше или меньше), `add_on`, `plan_info` |
| `roaming` | связь за границей | `activate_roaming`, `roaming_not_working`, `roaming_charges` |
| `sim_esim` | сама SIM или eSIM | `activation`, `replacement` |
| `account` | управление аккаунтом | `access_pin`, `account_management` (личные данные, владелец и пользователи, отмена услуги) |
| `device_support` | настройки телефона или планшета | `settings` (сюда же настройка нового телефона), `hotspot`, `call_features` (сюда же голосовая почта) |
| `equipment` | физические товары | `purchase_upgrade`, `accessories`, `repair_warranty`, `insurance_claim`, `trade_in_return` |
| `digital_services` | цифровые подписки и сервисы | `streaming_tv`, `cloud_storage`, `iot_smart_home`, `apps_issue`, `mobile_payments`, `security_services` |
| `security_fraud` | угрозы и приватность | `spam_scam`, `account_compromised`, `privacy_concern` |
| `lost_stolen` | потеряли или украли устройство или SIM | `block_sim`, `device_blocking` |
| `other` | это не запрос в поддержку | `thanks`, `off_topic` (приветствие без запроса, разговор не про связь, непонятно о чём) |

Определение каждого sub-intent в одну строку есть в `configs/taxonomy.yaml`, раздел `sub_intent_descriptions`.

### Примеры из корпуса

- `network_coverage`
  - `no_signal`: «Yeah, I'm not getting any signal at all. I've tried restarting my phone...»
  - `outage`: «Okay, let me check. (pause) Yeah, it looks like there's an outage in my area.»
  - `weak_signal_area`: «Hi, I'm calling about my mobile hotspot. I signal strength is really weak...» Хотспот тут упомянут, но жалуются на слабый сигнал.
- `call_quality`
  - `dropped_calls`: «I've been experiencing dropped calls, poor reception, and data connectivity problems.» Звонки названы первыми.
  - `cannot_call`: «I'm not able to make or receive calls and my data isn't working».
- `mobile_data`
  - `slow_speed`: «I'm not getting the data speeds that I'm supposed to be getting. It's really slow»
  - `data_limit`: «I've received notifications that I've exceeded my limit»
  - `no_internet`: «I'm having trouble connecting to the internet on my phone»
- `messaging`
  - `sms_not_received`: «I'm not receiving notifications for messages I've received»
  - `sms_not_sent` (MMS): «I'm having trouble sharing my photos with others... the file size exceeds the maximum»
- `billing`
  - `unexpected_charge`: «I'm calling about some unauthorized charges on my bill. I didn't sign up for any music streaming»
  - `bill_explanation`: «I received it yesterday, but I'm not sure how to interpret the charges»
  - `refund`: «Can I get a refund for the extra fee?»
- `payment`
  - `payment_setup`: «I need help setting up automatic payments for my bill»
  - `payment_failed`: «every time I enter my payment information ... the website keeps...»
- `plan_change`
  - `switch_plan`: «I'm currently on the 1GB plan, but I think I need to upgrade»
  - `plan_info`: «I'm calling to inquire about any discounts or promotions available for 5G plans»
  - `add_on`: «Yes, I want to add international calling to my plan»
- `roaming`
  - `activate_roaming`: «I'm going to be traveling abroad soon and I want to make sure I have the best plan»
  - `roaming_not_working`: «I've been trying to use my phone abroad and it's not working»
  - `roaming_charges`: «I've been using my phone to navigate... I'm experiencing some unexpected or excessive charges» (клиент за границей)
- `sim_esim`
  - `replacement`: «My current SIM seems to be malfunctioning», «it says "Invalid SIM card"»
  - `activation`: «I need to activate a new SIM»
- `account`
  - `access_pin`: «I'm having trouble accessing my account online... my password is incorrect»
  - `account_management`: «I'm calling to cancel my mobile service. It's just too expensive for me.» и «I need some help managing the accounts on my family plan» (добавить или убрать пользователя)
- `device_support`
  - `settings`: «my smartwatch... I can't seem to connect it to my phone» (сопряжение), «I just got a new smartphone and I'm not sure how to use some of the features» (новый телефон)
  - `call_features`: «I'm having some issues with my call forwarding», «it just says "Welcome to Union Mobile" and then hangs up» (это голосовая почта)
- `equipment`
  - `repair_warranty`: «I dropped my phone and the screen is cracked. I'd like to schedule a repair»
  - `insurance_claim`: «I need help with completing my insurance claim form»
  - `accessories`: «my power bank... it's been overheating»
  - `trade_in_return`: «I'm calling about the status of my trade-in request»
  - `purchase_upgrade`: «I need to upgrade my device. My current phone is a few years old»
- `digital_services`
  - `streaming_tv`: «I'm not getting the channels that I'm supposed to have according to my plan»
  - `cloud_storage`: «the backup process keeps failing»
  - `iot_smart_home`: «I'm having trouble connecting my IoT devices to Wi-Fi»
  - `apps_issue`: «Instagram and Facebook on my tablet keep crashing»
  - `mobile_payments`: «I'm having some trouble redeeming my digital gift card»
  - `security_services`: «I'm calling about my Mobile VPN. I want to make sure it's configured properly»
- `security_fraud`
  - `spam_scam`: «I've been getting a lot of spam calls lately»
  - `account_compromised`: «I suspect my device or account has been compromised... charges that I didn't recognize»
  - `privacy_concern`: «I want to know if my personal information is being shared»
- `lost_stolen`
  - `block_sim`: «I need a replacement SIM card. Mine was stolen last night.»
  - `device_blocking`: «report a lost or stolen device and request assistance with remotely blocking data usage»
- `other`
  - `thanks`: «No, that's all for now. Thank you so much for your help, Diana.»
  - `off_topic`: «This is ridiculous! I can't believe I'm being treated like this!» Темы нет ни в реплике, ни в контексте.

### Спорные случаи

| Ситуация | Что ставим |
|---|---|
| Часы, наушники или колонка не подключаются к телефону | `device_support/settings` |
| Аксессуар или устройство сломалось, не заряжается, греется | `equipment/repair_warranty`, если клиент спрашивает про ремонт или гарантию; `equipment/accessories`, если про сам аксессуар |
| Фитнес-браслет не считает шаги, проблемы с приложением здоровья | `digital_services/apps_issue` |
| Умный дом, IoT-платформа, IoT-тариф | `digital_services/iot_smart_home`. IoT-тариф и счёт за него тоже сюда, если разговор про IoT |
| VPN, антивирус, родительский контроль, которые клиент подключил как услугу | `digital_services/security_services` |
| Спам, взлом, страх за свои данные | `security_fraud` |
| Международные звонки из дома (пакет, тариф) | `plan_change/add_on`. Если клиент за границей, то `roaming` |
| Международная SIM для поездки | `roaming/activate_roaming` |
| Тариф «Mobile Hotspot Plan» | смотрим, на что жалуются: на скорость → `mobile_data/slow_speed`, на настройку → `device_support/hotspot` |
| «Какой у меня баланс», «сколько я должен» | `billing/bill_explanation`. Пополнить предоплату → `payment/payment_setup` |
| Хочет отключиться, потому что плохая связь | `account/account_management`: ставим то, чего клиент хочет добиться |
| Жалуется на поддержку без темы («I've been transferred three times») | тема из контекста, а если её там нет, `other/off_topic` |
| Перенос номера | в корпусе почти не встречается. Уйти к другому оператору → `account/account_management`, перейти к нам → `plan_change/plan_info` |
| PUK, «SIM locked», eSIM | PUK и блокировка SIM → `sim_esim/replacement`, eSIM → `sim_esim/activation` |

## 3. Sentiment

Правило взято у P3 (`docs/guidelines_ner_urgency.md`, §5) без изменений.

- `negative`: клиент жалуется на проблему, которая его касается, даже если пишет вежливо. Сюда же раздражение, тревога и сарказм. «Hi, I'm having some trouble with my voicemail... It's really frustrating» → `negative`. Вежливое «Hi, I'm having trouble pairing my device, can you help?» тоже `negative`, ведь у клиента что-то сломалось.
- `neutral`: вопрос, просьба, ответ на уточнение, факт без жалобы. «Can you tell me more about the trade-in process?», «It's an iPhone 12 Pro».
- `positive`: благодарность или довольный клиент. «Wow, thank you so much! That's great customer service.»
- Если в реплике и то и другое («thanks, but it still doesn't work»), ставим `negative`: проблема ещё не решена.

Поэтому среди реплик с проблемой чаще всего будет `negative`, так и задумано. P3 объясняет это в своих правилах, где описан `negative_bump` в маршрутизации.

## 4. Urgency

Полные определения и порядок проверки лежат в `docs/guidelines_ner_urgency.md`, §4 (P3). Проверяйте сверху вниз и остановитесь на первом подходящем уровне.

1. `critical`: украли или потеряли устройство, мошенничество или взлом, экстренный случай, связи нет совсем, клиент обращается повторно и явно раздражён.
2. `high`: не работает основная услуга (звонки, интернет, SMS, SIM, оплата, роуминг, когда клиент за границей); спор о деньгах или неожиданное списание (от $100 и выше минимум `high`); повторное обращение без раздражения; клиент пишет «urgent» или «asap».
3. `medium`: услуга работает хуже или есть обходной путь; не работает второстепенная функция (голосовая почта, хотспот, MMS, приложение, аксессуар); действие с аккаунтом (отключение, смена владельца).
4. `low`: вопрос, просьба об информации, всё работает. У `other` urgency всегда `low`.

Urgency оценивает проблему во всём диалоге, а не только в этой реплике. Если клиент раньше написал «no service at all», то его ответ «It's an iPhone 12» тоже получает `critical`.

Для новых intent (пока не согласовано с P3): проблемы с `equipment` и `digital_services` обычно `medium`, вопросы о них `low`. Для `security_fraud`: `spam_scam` → `medium`, `account_compromised` → `critical`, `privacy_concern` без реального инцидента → `low`.

## 5. NER

Все правила лежат в `docs/guidelines_ner_urgency.md`, §1–3 (P3). Коротко:

- типы: `SERVICE`, `DEVICE`, `TIME_PERIOD`, `LOCATION`, `AMOUNT`, `NETWORK_TECH`, `PLAN`;
- притяжательные слова, артикли и предлоги в сущность не включаем («my iPhone» → `iPhone`);
- одна сущность не может лежать внутри другой;
- персональные данные и общие слова («service», «network», «signal», «account», «bill») не размечаем. А вот «phone», «tablet», «SIM card» — это `DEVICE`.

В листе все сущности реплики пишутся в одну ячейку `entities`, через вертикальную черту:

```
DEVICE: iPhone 12 Pro | TIME_PERIOD: yesterday | LOCATION: Japan
```

Текст сущности копируйте из реплики буква в букву, иначе импорт её не найдёт. Позиции в тексте считает код. Если одна сущность встречается в реплике дважды, запишите её два раза.

## 6. Процесс gold-разметки

**Что у вас есть.** У каждого свой лист `data/annotation/batch_N.csv`, где N — ваш номер (1–5), примерно 150 строк.

Удобнее всего размечать в `app/annotator.html`. Откройте этот файл двойным кликом в браузере и перетащите в него свой лист. Ничего устанавливать не нужно, файл никуда не отправляется. Строки показываются порциями, есть выпадающие списки, подсказки к каждому классу и разметка сущностей выделением мышью. Прогресс сохраняется в браузере. В конце нажмите «Скачать CSV» и сдайте скачанный файл.

Можно и по-старому, в Google Sheets или Excel (кодировка UTF-8). Ниже описаны колонки листа.

**Колонки листа:**

| Колонка | Что с ней делать |
|---|---|
| `row`, `id`, `text`, `context` | только читать, не менять |
| `pair` | только читать. Если не пустая, это строка пересечения (см. ниже) |
| `intent`, `sub_intent`, `sentiment`, `urgency`, `entities` | ваша разметка |
| `comment` | сомнения, если они есть |
| `done` | поставьте `1`, когда закончили строку |
| `llm_intent`, `llm_sub_intent`, `llm_sentiment`, `llm_urgency`, `llm_entities` | копия ответа LLM для сравнения, не трогать |

**Два вида строк.**

- Строка с пустым `pair` уже заполнена ответом LLM. Проверьте каждую метку и исправьте неверные. Если всё правильно, просто поставьте `done = 1`.
- Строка, где в `pair` что-то написано, приходит без подсказки: колонки разметки пустые. Таких строк в каждом листе 60, их нужно заполнить самому с нуля.

  Ту же строку размечает ещё один человек. В `pair` стоят номера двух листов, ваш и его. Например, вы размечаете `batch_2.csv` и видите `pair = 2-4`. Значит, точно такая же строка есть в `batch_4.csv`, и её владелец разметит её отдельно от вас.

  Не обсуждайте эти строки с напарником, пока оба не сдали листы. Потом мы сравним, как два человека разметили одно и то же (это Cohen's κ). Если договориться заранее, сравнение ничего не покажет.

**Как выбирать метку.** Сначала intent по таблице из §2, потом sub-intent из его списка. Если не уверены, загляните в «Спорные случаи». Потом sentiment (§3), urgency (§4) и сущности (§5). Пишите значения точно как в таблицах, маленькими буквами, например `mobile_data`, `slow_speed`, `negative`, `high`. Импорт проверяет каждое значение и сообщит об опечатках.

**Сдача.** Сохраните файл как CSV (UTF-8) с тем же именем и отдайте тимлиду.

**Что потом.**

1. Тимлид запускает импорт. Он проверяет значения, считает κ и собирает `data/annotation/disagreements.csv` со строками, где напарники разошлись.
2. По каждому расхождению тимлид решает, какая метка верная, и пишет её в `data/annotation/adjudication.csv` (колонки `id,intent,sub_intent,sentiment,urgency,entities`, пустая ячейка значит «оставить как есть»).
3. Импорт запускается ещё раз и создаёт `data/processed/gold.jsonl`, из него получается test.
4. Решения по спорным строкам добавляем в таблицу «Спорные случаи» в §2.

**Время.** Около 2–2,5 часа на лист. Строки с подсказкой LLM проверяются быстро, на пустые уходит основное время.

**Для защиты.** Подсказка LLM ускоряет работу, но человек часто соглашается с ней, даже когда она неверна. Поэтому согласие LLM с gold на подсказанных строках может выглядеть лучше, чем на самом деле. Строки пересечения мы специально оставили пустыми, так что κ по ним честный.
