"""Совместная оценка поиска и черновиков на базе из 120 статей без запуска P2 и P3."""

from collections import Counter
import json

from p4_retrieval.evaluate import load_eval_set
from .pipeline import Pipeline
from .utils import ROOT


def evaluate_dev():
    service = Pipeline(use_models=False)
    if service.generator.llm.backend != "mock":
        raise ValueError("Для оценки экстрактивного варианта выберите backend mock.")
    records = load_eval_set(service.search.index.cfg["eval"]["dev_path"])
    rows = []
    for item in records:
        result = service.run(item["query"], item.get("context"))
        gold = set(item["relevant_kb_ids"])
        cited = set(result["citations"])
        rows.append({
            "id": item["id"], "answerable": item["answerable"],
            "answered": result["status"] == "ok", "grounded": result["grounded"],
            "citations": sorted(cited), "relevant_kb_ids": sorted(gold),
            "relevant_citation": bool(cited & gold),
            "refusal_reason": result["refusal_reason"],
        })
    eligible = [r for r in rows if r["answerable"]]
    issued = [r for r in rows if r["answered"]]
    metrics = {
        "n": len(rows), "answerable": len(eligible), "answered": len(issued),
        "correct_refusals": sum(not r["answerable"] and not r["answered"] for r in rows),
        "false_refusals": sum(not r["answered"] for r in eligible),
        "unsupported_requests_answered": sum(not r["answerable"] for r in issued),
        "with_relevant_citation": sum(r["relevant_citation"] for r in issued),
        "lexically_supported": sum(r["grounded"] for r in issued),
        "refusals": dict(Counter(r["refusal_reason"] for r in rows if not r["answered"])),
    }
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "full_kb_dev.json").write_text(
        json.dumps({"metrics": metrics, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metrics


if __name__ == "__main__":
    print(evaluate_dev())
