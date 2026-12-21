"""Калибровка на dev. Эталонная тема используется только для сравнения."""

import json

import yaml

from .evaluate import evaluate, load_eval_set, noisy_intents
from .kb import load_taxonomy
from .retriever import Retriever
from .utils import ROOT, load_config


def calibrate():
    """Сохраняет метрики и порог для поиска без подсказки классификатора."""
    cfg = load_config("retrieval")
    examples = load_eval_set(cfg["eval"]["dev_path"])
    index = Retriever.load({**cfg, "fallback_to_bm25": False})
    valid_ids = {a.kb_id for a in index.articles}
    for item in examples:
        ids = set(item["relevant_kb_ids"])
        if not ids <= valid_ids or bool(ids) != item["answerable"]:
            raise ValueError(f"Некорректная разметка запроса {item['id']}")
    metrics, predictions = evaluate(index, examples, cfg["eval"]["ks"])
    threshold = metrics["refusal"]["suggested_threshold"]
    cfg["refusal_score_threshold"] = threshold
    taxonomy = load_taxonomy(cfg["taxonomy_path"])["intents"]
    comparison = {"Без подсказки": metrics}
    for p in cfg["eval"]["intent_noise_p"]:
        intents = noisy_intents(examples, p, list(taxonomy), cfg["eval"]["seed"])
        label = "Эталонная тема" if not p else f"Ошибочная тема с вероятностью {p:.0%}"
        comparison[label] = evaluate(index, examples, intents=intents)[0]
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "retrieval_dev.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (reports / "ranking.jsonl").open("w", encoding="utf-8") as file:
        for row in predictions:
            row["accepted"] = row["best_score"] >= threshold
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    (ROOT / "retrieval.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return comparison, predictions
