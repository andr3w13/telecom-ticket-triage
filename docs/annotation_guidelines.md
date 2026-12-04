# Гайдлайны разметки

Владельцы: P1 (intent, sentiment), P3 (NER, urgency). Заполняется на этапе 1.

## Intent / sub-intent
Таксономия: `configs/taxonomy.yaml`. TODO: определения и пограничные случаи с примерами.

## Sentiment
TODO.

## Urgency
- `low` — вопрос, информация
- `medium` — неудобство, есть обходной путь
- `high` — услуга не работает, денежный спор
- `critical` — полная потеря связи, кража или мошенничество, повторное обращение с негативом

TODO: примеры.

## NER
Типы: SERVICE, DEVICE, TIME_PERIOD, LOCATION, AMOUNT, NETWORK_TECH, PLAN. TODO: границы спанов и примеры.
