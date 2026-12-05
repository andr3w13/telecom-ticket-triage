# P3 — NLP Engineer: NER, sentiment / urgency, маршрутизация

Зона: `src/triage/ner/`, `src/triage/attributes/`, `src/triage/routing.py`, `configs/ner_gazetteers.yaml`,
`configs/attribute_rules.yaml`, `configs/routing.yaml`, `notebooks/20_p3_ner_attributes.ipynb`.
Подробности: [handoff/P3_ner_attributes.md](../handoff/P3_ner_attributes.md).

## Что уже есть

- **NER.**
  - Конвертация спанов в BIO и метрика seqeval strict.
  - Rule-baseline на регулярных выражениях и газеттирах.
  - Код для `roberta-base` token classification и для сравнения с GLiNER zero-shot.
  - `NERTagger` переключается между rules, model и gliner; если модели нет, работает на правилах.
- **Sentiment и urgency.**
  - TF-IDF baseline.
  - Конфиги transformer под тренер P2.
  - Правила-сигналы urgency, которые могут только повысить уровень: кража, мошенничество, полная потеря связи,
    повторное обращение. Их можно включить или выключить, есть абляция.
- **Маршрутизация.**
  - Очереди для всех 16 intent, включая новые `equipment → L1_equipment`, `digital_services → L1_digital`,
    `security_fraud → L2_security`.
  - Уровень `critical` уходит в L2.
  - Для `lost_stolen` urgency не ниже `critical`.
  - Связка negative + high повышает приоритет.
- Всё подключено в `pipeline.py`: urgency проходит через `adjust_urgency`, sentiment передаётся в маршрутизацию.
- Гайдлайны: [guidelines_ner_urgency.md](../guidelines_ner_urgency.md).
- Метрики на фикстуре завышены (фикстуру и правила писал один человек), **реальных цифр пока нет.**

## Что делать дальше

1. **Подтвердить уточнения urgency**, которые P1 добавил для новых intent:
   - поломка аксессуара или приложения → medium;
   - спам → medium;
   - взлом → critical;
   - опасение за приватность без инцидента → low.

   Если не согласен, исправь до запуска silver-разметки или договорись с P1.
2. После `train/val.jsonl` от P1, локально:
   - `python -m triage.cli eval-ner --backend rules`;
   - `python -m triage.cli train-attributes`, это TF-IDF;
   - разобрать ошибки rule-NER **на val** и дополнить `configs/ner_gazetteers.yaml`.
3. Colab (T4): `notebooks/20_p3_ner_attributes.ipynb` → Run all.
   - NER на roberta, около 15 минут, и GLiNER.
   - Sentiment и urgency на transformer.
   - Абляция правил urgency, latency.

   Результат приходит в `p3_reports.zip`. Распаковать в `reports/`, закоммитить.
4. Переключить демо на обученные модели:
   - `configs/models/ner.yaml`: `backend: model`;
   - `configs/models/attributes.yaml`: `backend: transformer` и пути к весам;
   - `urgency_rules.enabled` выставить по абляции **на val**.
5. Error analysis для слайдов:
   - confusion matrix urgency;
   - 30+ ошибок NER по категориям: границы спана, путаница типов, пропуски;
   - какие сигналы urgency помогают, а какие мешают.
6. Если не укладываемся в latency: `max_length: 128` или `distilroberta-base`.

## Цели

NER entity F1 (strict) ≥ 0.75. Sentiment и urgency macro-F1 ≥ 0.75.

## Зависимости

От P1: данные. От P2: тренер. Твоя маршрутизация влияет на UI P5.
