"""Пакетная обработка. Эталонные ответы используются только для оценки."""

from collections import Counter
import re
from statistics import median
from time import perf_counter

from .pipeline import Ticket
from p1_data.доп_файлы_eda.preprocess import mask_pii


LABELS = ("intent", "sub_intent", "sentiment", "urgency", "queue", "priority")
NAMES = {
    "intent": "Категория", "sub_intent": "Подкатегория", "sentiment": "Тональность",
    "urgency": "Срочность модели", "queue": "Подразделение", "priority": "Приоритет",
    "entities": "Сущности", "answer": "Текст ответа", "answerable": "Наличие ответа",
    "relevant_kb_ids": "Статьи",
}


def prepare(payload):
    """Сопоставляет обращения и эталоны по ID независимо от порядка строк."""
    if isinstance(payload, list):
        payload = {"records": payload}
    if not isinstance(payload, dict):
        raise ValueError("Ожидается массив обращений.")
    records = payload.get("records")
    answers = payload.get("answers")
    if not isinstance(records, list) or not records:
        raise ValueError("В файле нет обращений.")
    if answers is not None and (not isinstance(answers, list) or not answers):
        raise ValueError("Файл эталонов должен содержать непустой список ответов.")

    def indexed(items, name):
        index = {}
        for n, item in enumerate(items, 1):
            if isinstance(item, str) and answers is None:
                item = {"text": item}
            if not isinstance(item, dict):
                raise ValueError(f"{name}, запись {n}. Ожидается объект JSON.")
            key = item.get("id", n if answers is None else None)
            if type(key) not in (str, int) or not str(key).strip():
                raise ValueError(f"{name}, запись {n}. Укажите непустой id.")
            key = str(key).strip()
            if key in index:
                raise ValueError(f"{name}, запись {n}. Повторяется id {key[:100]}.")
            index[key] = item
        return index

    inputs = indexed(records, "Обращения")
    refs = indexed(answers, "Эталоны") if answers is not None else inputs
    linked = []
    for key, item in inputs.items():
        ref = refs.get(key, {})
        gold = extract_reference(ref)
        if key in refs and answers is not None and not gold:
            raise ValueError(f"Для id {key[:100]} нет распознаваемых эталонных полей.")
        linked.append((key, item, gold))
    if answers is not None and not inputs.keys() & refs.keys():
        raise ValueError("Нет общих id у обращений и эталонных ответов.")
    return linked, sorted(refs.keys() - inputs.keys())


def extract_reference(item):
    nested = item.get("expected", item.get("labels", item.get("answer")))
    ref = {**item, **nested} if isinstance(nested, dict) else item
    out = {}
    for key in LABELS:
        value = ref.get(key)
        if key in ("queue", "priority") and isinstance(ref.get("route"), dict):
            value = ref["route"].get(key, value)
        if isinstance(value, dict):
            value = value.get("label")
        if isinstance(value, str) and value.strip():
            out[key] = value.strip()
    if "/" in out.get("sub_intent", ""):
        parent, out["sub_intent"] = out["sub_intent"].split("/", 1)
        out.setdefault("intent", parent)
    if isinstance(ref.get("answerable"), bool):
        out["answerable"] = ref["answerable"]
    elif ref.get("status") in ("ok", "insufficient_context"):
        out["answerable"] = ref["status"] == "ok"
    for key in ("answer", "expected_answer", "reference_answer", "draft_answer"):
        if isinstance(ref.get(key), str) and ref[key].strip():
            out["answer"] = mask_pii(ref[key].strip())
            break
    ids = ref.get("relevant_kb_ids", ref.get("expected_kb_ids"))
    if isinstance(ids, list) and ids:
        if str(ref.get("id", "")).startswith("gen-") and "expected_kb_ids" in ref:
            raise ValueError("В generation_eval используется отдельная база из 12 статей. Для неё откройте раздел 5.4.")
        out["relevant_kb_ids"] = [str(x) for x in ids]
    if isinstance(ref.get("entities"), list):
        out["entities"] = []
        for e in ref["entities"]:
            if (not isinstance(e, dict) or not isinstance(e.get("label"), str)
                    or type(e.get("start")) is not int or type(e.get("end")) is not int
                    or not 0 <= e["start"] < e["end"]):
                raise ValueError(f"Проверьте start, end и label сущностей для id {item.get('id')}.")
            out["entities"].append({k: e[k] for k in ("label", "start", "end")})
    return out


def process_one(service, key, item, expected):
    """Исключает метки из входа модели и сокращает выдачу поиска в отчёте."""
    start = perf_counter()
    row = {"id": key, "expected": expected, "differences": [], "warnings": []}
    text = item.get("text", item.get("message", item.get("query")))
    context = item.get("context") or []
    try:
        Ticket(text=text, context=context)
    except ValueError:
        row.update(status="error", error="Проверьте text и context. Допустимые роли client и agent.")
        return row
    try:
        row.update(service.run(text, context))
    except Exception as exc:
        row.update(status="error", error=f"Ошибка обработки ({type(exc).__name__}).")
        return row
    row["latency_ms"] = round((perf_counter() - start) * 1000, 1)
    row["retrieved_articles"] = [
        {k: hit[k] for k in ("kb_id", "title", "score", "accepted")}
        for hit in row["retrieved_articles"]
    ]
    row.update({k: (row.get("route") or {}).get(k) for k in ("queue", "priority", "sla_minutes")})
    row["model_urgency"] = row.get("attributes", {}).get("urgency", {}).get("label", row.get("urgency"))
    if "entities" in expected:
        if text != row["text"] or any(e["end"] > len(text) for e in expected["entities"]):
            row["warnings"].append("NER пропущен при оценке. Проверьте границы и маскирование текста.")
            row["skip_ner"] = True
    return row


def ratio(a, b):
    return round(a / b, 6) if b else None


def f1(tp, fp, fn):
    return ratio(2 * tp, 2 * tp + fp + fn)


def scores(rows):
    """Учитывает для каждой задачи только доступные пары эталон и прогноз."""
    metrics = {}
    for field in LABELS:
        pairs = []
        for row in rows:
            truth = row["expected"].get(field)
            pred = row.get("model_urgency" if field == "urgency" else field)
            if truth is not None and pred is not None:
                pairs.append((truth, pred))
                if truth != pred:
                    row["differences"].append(field)
        if pairs:
            support = Counter(a for a, _ in pairs)
            predicted = Counter(b for _, b in pairs)
            correct = Counter(a for a, b in pairs if a == b)
            labels = support.keys() | predicted.keys()
            macro = sum(2 * correct[k] / (support[k] + predicted[k]) for k in labels)
            metrics[field] = {"n": len(pairs), "accuracy": ratio(sum(correct.values()), len(pairs)),
                              "macro_f1": ratio(macro, len(labels))}

    counts = Counter()
    for row in rows:
        gold = row["expected"]
        if "entities" in gold and row.get("attributes") and not row.get("skip_ner"):
            def spans(items):
                return {(e["start"], e["end"], e["label"]) for e in items}

            truth, pred = spans(gold["entities"]), spans(row["entities"])
            counts["ner"] += 1
            counts["tp"] += len(truth & pred)
            counts["fp"] += len(pred - truth)
            counts["fn"] += len(truth - pred)
            if truth != pred:
                row["differences"].append("entities")
        if "answerable" in gold:
            refused = row["status"] == "insufficient_context"
            counts["refusal"] += 1
            counts["right"] += (not refused) == gold["answerable"]
            counts["true_refusal"] += refused and not gold["answerable"]
            counts["false_refusal"] += refused and gold["answerable"]
            counts["missed_refusal"] += not refused and not gold["answerable"]
            if refused == gold["answerable"]:
                row["differences"].append("answerable")
        if "relevant_kb_ids" in gold:
            ids = set(gold["relevant_kb_ids"])
            hits = [a["kb_id"] for a in row["retrieved_articles"]]
            counts["kb"] += 1
            counts["hit"] += bool(ids.intersection(hits[:5]))
            counts["cited"] += bool(ids.intersection(row["citations"]))
            if not ids.intersection(row["citations"]):
                row["differences"].append("relevant_kb_ids")
        if "answer" in gold:
            def words(text):
                text = re.sub(r"\[KB-\d+\]", "", text, flags=re.I)
                return Counter(re.findall(r"\w+", text.casefold()))

            truth, pred = words(gold["answer"]), words(row["draft_answer"])
            overlap = sum((truth & pred).values())
            row["word_f1"] = ratio(2 * overlap, sum(truth.values()) + sum(pred.values())) or 0
            counts["text"] += 1
            counts["word_f1"] += row["word_f1"]
            exact = " ".join(gold["answer"].split()) == " ".join(row["draft_answer"].split())
            counts["exact"] += exact
            if not exact:
                row["differences"].append("answer")
    if counts["ner"]:
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        metrics["entities"] = {"n": counts["ner"], "precision": ratio(tp, tp + fp),
                               "recall": ratio(tp, tp + fn), "micro_f1": f1(tp, fp, fn)}
    if counts["refusal"]:
        metrics["answerable"] = {"n": counts["refusal"], "accuracy": ratio(counts["right"], counts["refusal"]),
                                 "refusal_f1": f1(counts["true_refusal"], counts["false_refusal"], counts["missed_refusal"])}
    if counts["kb"]:
        metrics["relevant_kb_ids"] = {"n": counts["kb"], "recall_at_5": ratio(counts["hit"], counts["kb"]),
                                      "relevant_citation_rate": ratio(counts["cited"], counts["kb"])}
    if counts["text"]:
        metrics["answer"] = {"n": counts["text"], "exact_match": ratio(counts["exact"], counts["text"]),
                             "word_f1": ratio(counts["word_f1"], counts["text"])}
    return metrics


def summarize(rows, extra):
    valid = [row for row in rows if row["status"] != "error"]
    metrics = scores(valid)
    # Для NER действует соглашение seqeval zero_division=0.
    notes = {}
    ner = metrics.get("entities", {})
    for key, reason in {
        "precision": "Модель не выделила ни одной сущности.",
        "recall": "В эталонной разметке выбранных обращений нет сущностей.",
        "micro_f1": "Сущности отсутствуют и в прогнозах, и в эталоне.",
    }.items():
        if key in ner and ner[key] is None:
            ner[key] = 0.0
            notes[key] = reason + " При нулевом знаменателе значение метрики принято равным 0."
    summary = {
        "total": len(rows), "processed": len(valid), "errors": len(rows) - len(valid),
        "drafts": sum(r["status"] == "ok" for r in valid),
        "refused": sum(r["status"] == "insufficient_context" for r in valid),
        "warnings": sum(bool(r["warnings"]) for r in valid),
        "review": sum(r["requires_review"] for r in valid),
        "with_reference": sum(bool(r["expected"]) for r in rows),
        "differences": sum(bool(r["differences"]) for r in valid),
        "median_ms": median([r["latency_ms"] for r in valid]) if valid else None,
    }
    distributions = {k: dict(Counter(r[k] for r in valid if r.get(k)))
                     for k in ("intent", "sentiment", "urgency", "queue", "priority")}
    return {"summary": summary, "metrics": metrics, "metric_notes": notes, "distributions": distributions,
            "missing_reference_ids": [r["id"] for r in rows if not r["expected"]],
            "unused_reference_ids": extra, "results": rows}
