# Гайдлайны разметки: NER, urgency, sentiment

Документ дополняет `docs/annotation_guidelines.md`. Эти правила используются в промпте LLM-разметки silver и при ручной проверке gold. Из них же собраны `configs/ner_gazetteers.yaml` и `configs/attribute_rules.yaml`.

Если пример не подходит ни под одно правило, его не размечают «по ощущению»: такие случаи и принятые по ним решения собраны в разделе «Спорные случаи» в конце.

---

## 1. NER: общие правила

**Формат.** Сущность хранится как char-спан по полю `text`: `{"start", "end", "label", "text"}`, где `text == message[start:end]`. Для обучения спаны переводятся в BIO-теги (IOB2) по словам. Код: `src/triage/ner/bio.py`.

**Границы спана.**
1. Спан начинается и заканчивается на границе слова. Нельзя размечать половину слова: в `iphone's` размечаем `iphone`, апостроф с `s` в спан не входят.
2. Притяжательные местоимения и артикли в спан не входят: `my iPhone 13` → `iPhone 13`, `the unlimited plan` → `unlimited plan`. Исключение: устойчивые выражения времени вида `the past two days`, `the day before yesterday`, где артикль входит в выражение.
3. Предлоги не входят: `since monday` → `monday`, `for 3 days` → `3 days`, `in Chicago` → `Chicago`, `at home` → `home`.
4. Вложенных сущностей нет. Если одна сущность лежит внутри другой, берём внешнюю (самую длинную): `10GB data plan` — это один `PLAN`, без отдельного `AMOUNT` и `SERVICE` внутри.
5. Знаки препинания на краях не входят: `$20.` → `$20`.
6. Одинаковая сущность, встреченная дважды, размечается дважды.
7. PII (PIN, номера телефонов, карт, имена) не размечаем как сущности. Их маскирует препроцессинг (`<PIN>`, `<PHONE>`).

**Что не размечаем, даже если похоже на сущность:**
- общие слова `service`, `network`, `connection`, `signal`, `coverage`, `account`, `bill`;
- `phone number`, `personal data`, `customer service`, `payment plan` (рассрочка, а не тариф);
- название оператора `Union Mobile`;
- операционные системы (`Android 12`, `iOS 17`);
- расплывчатые места: `my area`, `here`, `everywhere`.

## 2. Типы сущностей

| Тип | Что это | Размечаем | Не размечаем |
|---|---|---|---|
| `SERVICE` | Телеком-услуга или функция, с которой у клиента вопрос | `internet`, `mobile data`, `data`, `calls`, `texts`, `SMS`, `MMS`, `picture messages`, `voicemail`, `roaming`, `international roaming`, `hotspot`, `tethering`, `caller ID`, `call forwarding`, `autopay`, `cloud backup`, `call recording`, `video streaming` | `service`, `connection`, `network`; глагол `calling` («I'm calling about...») |
| `DEVICE` | Устройство или его модель, а также SIM/eSIM как физический или виртуальный носитель | `phone`, `tablet`, `laptop`, `router`, `modem`, `smartwatch`, `SIM`, `SIM card`, `eSIM`, `iPhone 13 Pro`, `Samsung Galaxy S21 Ultra`, `Pixel 7`, `Motorola Edge`, `Xiaomi Mi 11` | ОС (`Android 12`); `phone number`; `PUK code`, `IMEI` |
| `TIME_PERIOD` | Когда началась проблема, сколько длится, когда повторяется | `yesterday`, `this morning`, `last week`, `monday`, `Sunday mornings`, `the past two days`, `3 days`, `2 weeks straight`, `a week now`, `weeks now`, `every evening`, `8am`, `3/15`, `last billing cycle` | Предлог (`since`, `for`, `on`); частота цены (`$150 a month`); «every time I try» |
| `LOCATION` | Где возникает проблема или куда едет клиент | Города, страны, районы: `Chicago`, `Los Angeles`, `Mexico`, `downtown`; типы мест: `home`, `office`, `basement`, `apartment`, `airport`, `hotel`, `subway`; почтовый индекс после `zip` | `my area`, `here`; притяжательные (`my house` → `house`) |
| `AMOUNT` | Денежная сумма или объём/количество услуги | `$45.99`, `120 dollars`, `$1,200.50`, `10GB`, `3 GB`, `500 minutes`, `100 texts` | Числа без единиц (`3 times`), номера счетов, PIN |
| `NETWORK_TECH` | Технология или параметр сети | `2G`/`3G`/`4G`/`5G`, `LTE`, `4G LTE`, `5G UC`, `VoLTE`, `Wi-Fi`, `Wi-Fi calling`, `APN`, `APN settings`, `Bluetooth` | `network`, `signal`, `bars` |
| `PLAN` | Тариф, пакет, опция с названием или типом | `unlimited plan`, `prepaid plan`, `family plan`, `premium plan`, `business unlimited plan`, `20GB plan`, `5G plan`, `Unlimited Plus`, `travel pass`, `roaming pass`, `data add-on` | Голое `plan` / `my current plan` / `a new plan` (нет названия или типа); `payment plan` |

**Почему так решили:**
- `Wi-Fi calling` отнесён к `NETWORK_TECH` (так он стоял в исходном списке сущностей: 3G/4G/5G/LTE/Wi-Fi calling), хотя по сути это функция. Главное, чтобы правило было одним для всех.
- `SIM`/`eSIM` отнесены к `DEVICE`: для маршрутизации важно, что речь о носителе, а не об услуге.
- `APN` отнесён к `NETWORK_TECH`: это параметр подключения к сети, он нужен для sub-intent `apn_settings`.
- Объёмы данных (`10GB`) считаем `AMOUNT`, кроме случая, когда объём входит в название тарифа (`10GB plan` → `PLAN`).

## 3. Примеры разметки NER

```
my internet has been super slow since monday on my iphone 13
   [internet]=SERVICE           [monday]=TIME_PERIOD [iphone 13]=DEVICE

I have no signal at all at home, I can't make calls or send texts for the past two days
                           [home]=LOCATION   [calls]=SERVICE [texts]=SERVICE [the past two days]=TIME_PERIOD

Why did my bill go up by 30 dollars after I switched to Unlimited Plus?
                          [30 dollars]=AMOUNT              [Unlimited Plus]=PLAN

I want to cancel my family plan, it's too expensive at $150 a month
                   [family plan]=PLAN                  [$150]=AMOUNT   ("a month" не размечаем: это цена в месяц)

my wi-fi calling drops every time I leave the office
   [wi-fi calling]=NETWORK_TECH                [office]=LOCATION   ("every time" не размечаем)
```

Ещё примеры лежат в `tests/fixtures/ner_attributes_sample.jsonl` (54 реплики, размечены вручную).

---

## 4. Urgency

Urgency отвечает на вопрос: **насколько быстро агент должен заняться обращением**. Смотрим, что клиент потерял и есть ли обходной путь. Тон клиента здесь не главное, для него есть sentiment.

Размечается срочность **проблемы, которую обсуждают в диалоге**, а не только текущей реплики. Если клиент отвечает на уточняющий вопрос («yes it's an iphone 12»), а раньше написал, что интернет не работает совсем, то urgency = `high`.

| Уровень | Определение | Примеры |
|---|---|---|
| `low` | Вопрос, запрос информации, простая просьба. Всё работает | «how do I set up wifi calling?», «what plans do you have?», «can you explain the 500 minutes on my statement?», приветствие, благодарность |
| `medium` | Неудобство или частичная деградация, есть обходной путь. Не работает второстепенная функция. Запрос на действие с аккаунтом без поломки | медленный интернет, слабый сигнал в одном месте, обрывы звонков иногда, не работает voicemail/MMS/hotspot, «why did my bill go up?», отмена тарифа, смена владельца |
| `high` | Основная услуга не работает (звонки, данные, SMS, SIM, оплата), есть денежный спор или неожиданное списание | «can't receive texts since friday», «5G stopped working», «charged $45.99 extra», «autopay failed», «SIM is locked (PUK)», «roaming doesn't work at all in London» |
| `critical` | Полная потеря связи, кража или потеря устройства, мошенничество, экстренная ситуация, повторное обращение вместе с негативом | «no signal at all, can't make calls or send texts», «my phone was stolen», «unauthorized purchases, it's fraud», «it's an emergency», «third time I'm calling, still doesn't work, ridiculous» |

**Порядок решения** (идём сверху вниз, останавливаемся на первом совпадении):
1. Кража или потеря устройства, мошенничество, экстренный случай, полная потеря всей связи → `critical`.
2. Повторное обращение («already called», «third time», «still not fixed») и клиент явно раздражён → `critical`. Без раздражения → `high`.
3. Не работает основная услуга или есть спор о деньгах → `high`.
4. Деградация, второстепенная функция, действие с аккаунтом → `medium`.
5. Иначе → `low`.

**Пограничные случаи:**
- «no service since 8am» в одном месте без слов «at all» и без жалобы на всё → `high`. Если явно сказано, что пропало всё (`total outage`, `completely dead`, `no service at all`) → `critical`.
- Крупная спорная сумма (≥ $100 вместе со словами charge/bill/refund) → минимум `high`.
- `urgent`, `asap`, `right away` сами по себе поднимают до `high`, но не выше.
- `other` (приветствие, спасибо) → всегда `low`.

**Правила в коде.** `configs/attribute_rules.yaml → urgency_signals` реализует пункты 1–2 и крупные суммы как *повышение* поверх модели: итог = max(уровень модели, уровень сигнала), понижать правила не умеют. Включаются они флагом `urgency_rules.enabled` в `configs/models/attributes.yaml`. Абляция «с правилами / без» считается в `notebooks/20_p3_ner_attributes.ipynb`. На val правила качество ухудшили, поэтому в итоговой конфигурации они выключены (`enabled: false`).

Маршрутизация дополнительно поднимает `lost_stolen` минимум до `critical` (`configs/routing.yaml`).

---

## 5. Sentiment

Sentiment — **тон клиента в этой реплике**. Это не то же самое, что серьёзность проблемы.

| Метка | Определение | Примеры |
|---|---|---|
| `negative` | Клиент жалуется на проблему, которая его затрагивает, или выражает недовольство, раздражение, тревогу | «my internet has been super slow», «I was charged extra and I don't know why», «this is ridiculous», «I'm so frustrated», «my phone was stolen» |
| `neutral` | Вопрос, просьба, ответ на уточнение, факт без жалобы и эмоций | «how do I transfer my eSIM?», «yes it's an iphone 12», «I need to update my email», «is 5G available in Austin?» |
| `positive` | Благодарность, удовлетворение, похвала | «thank you so much, that fixed it!», «perfect, that's exactly what I needed», «I love the new plan» |

**Пограничные случаи:**
- Вежливая жалоба («Hi, I can't receive texts since friday, could you help?») → `negative`: клиент сообщает о поломке, которая его затрагивает.
- Описание проблемы как ответ на вопрос агента без оценки («it shows only LTE») → `neutral`.
- Формальное «thanks» в конце жалобы («thanks, but it still doesn't work») → `negative`: решает основное содержание.
- Сарказм («great, my internet is down again») → `negative`.
- Смешанное («thanks for the fix, but the bill is still wrong») → по тому, что требует действия: здесь `negative`.

**Следствие для маршрутизации.** Раз почти любая жалоба получается `negative`, повышение приоритета «negative + high» (`configs/routing.yaml → negative_bump`) срабатывает только при уверенности модели ≥ 0.8. Иначе в приоритет P1 уехали бы почти все обращения уровня high.

---

## 6. Формат для LLM-разметки

Короткая версия правил для промпта:

```
Entities: return a list of {"text", "label"} where text is an exact substring of the message.
Labels: SERVICE, DEVICE, TIME_PERIOD, LOCATION, AMOUNT, NETWORK_TECH, PLAN.
Rules: no possessives/articles/prepositions in spans ("my iPhone 13" -> "iPhone 13",
"since monday" -> "monday"); no nested entities (take the longest); do not tag generic
words "service", "network", "connection", "plan", "phone number".
Urgency: low (question/info) | medium (inconvenience, workaround, secondary feature) |
high (core service down, money dispute) | critical (total loss of service, theft/loss,
fraud, emergency, repeat contact with frustration). Judge the issue of the whole dialog.
Sentiment: negative (complaint or frustration) | neutral (question/answer/request) |
positive (thanks/satisfaction).
```

Offsets (`start`/`end`) лучше считать кодом по точной подстроке, а не просить LLM: LLM часто ошибается в позициях символов. Если подстрока встречается несколько раз, берём вхождения по порядку.

## 7. Спорные случаи

Примеры, по которым разметчики не согласились, и принятое решение.

| Пример | Вопрос | Решение |
|---|---|---|
| «my hotspot isn't working on my laptop» | high или medium? | `medium`: hotspot — второстепенная функция, телефон работает |
| «$150 a month» | `a month` — TIME_PERIOD? | Нет: это период цены, а не время проблемы |
