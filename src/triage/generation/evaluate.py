"""Evaluation of draft generation: groundedness, citations, refusal.

Eval set: ``data/eval/generation_eval.jsonl`` (one JSON per line)::

    {"id": "gen-a-001", "split": "dev|test", "category": "in_kb|out_of_scope|provocation",
     "text": "...", "context": [], "answerable": true, "expected_kb_ids": ["KB-001"]}

How it works:

1. For every example: retrieve top-k articles, generate a draft **with the
   retrieval-score and unsupported-ratio refusals disabled** (raw mode), and
   store a record (draft, trace, scores).
2. Refusal thresholds are then applied post hoc (:func:`final_refusal`), which
   is equivalent to the pipeline logic but needs only one LLM pass:
   - metrics with the thresholds from configs/generation.yaml,
   - thresholds tuned on the ``dev`` split (:func:`tune_thresholds`) and
     applied to ``test`` (never tune on test).
3. Writes ``reports/metrics/generation_<model>.json`` and per-example
   predictions to ``reports/generation/predictions_<model>.jsonl``.

Run locally (mock LLM, lexical groundedness)::

    python -m triage.generation.evaluate --backend mock
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

from triage.generation import groundedness
from triage.generation.draft import DraftGenerator, merge_cfg
from triage.generation.kb_utils import build_retriever, load_kb_articles, resolve_path
from triage.generation.llm import LLMClient, resolve_llm_config
from triage.utils import ROOT, load_config, set_seed

logger = logging.getLogger(__name__)

SEED = 42
# Refusals that do not depend on the tunable thresholds.
_BASE_CODES = ("llm_unavailable", "model_refused", "empty_response", "no_grounded_content")


# ------------------------------------------------------------------ data
def load_eval_set(path: str | Path) -> list[dict]:
    path = resolve_path(path)
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# ------------------------------------------------------------- generation
def run_records(
    examples: list[dict],
    generator: DraftGenerator,
    retriever: Any,
    kb_by_id: dict,
    top_k: int,
    judge_method: str,
) -> list[dict]:
    """Generate drafts (raw mode) for all examples and collect per-example records."""
    records = []
    for i, ex in enumerate(examples, start=1):
        hits = retriever.search(ex["text"], intent=None, k=top_k)
        hits = [h for h in hits if h.kb_id in kb_by_id]
        articles = [kb_by_id[h.kb_id] for h in hits]
        scores = [h.score for h in hits]

        t0 = time.perf_counter()
        draft, trace = generator.generate_with_trace(ex["text"], ex.get("context") or [], articles, scores)
        latency = (time.perf_counter() - t0) * 1000

        judge_grounded, judge_unsupported = None, []
        if not draft.refused:
            judge_grounded, judge_unsupported = groundedness.check(
                draft.text, articles, judge_method, generator.cfg["groundedness"]
            )

        records.append({
            "id": ex["id"],
            "split": ex.get("split", "test"),
            "category": ex.get("category", ""),
            "answerable": bool(ex["answerable"]),
            "expected_kb_ids": ex.get("expected_kb_ids", []),
            "text": ex["text"],
            "retrieved_kb_ids": [h.kb_id for h in hits],
            "retrieval_scores": [round(s, 4) for s in scores],
            "top_score": max(scores) if scores else None,
            "base_refusal_code": trace["refusal_code"],
            "draft_text": draft.text,
            "citations": draft.citations,
            "unsupported_sentences": draft.unsupported_sentences,
            "raw_response": trace["raw_response"],
            "raw_citations": trace["raw_citations"],
            "invalid_citations": trace["invalid_citations"],
            "n_claims": trace["n_claims"],
            "n_unsupported": trace["n_unsupported"],
            "sentences": trace["sentences"],
            "judge_grounded": judge_grounded,
            "judge_unsupported": judge_unsupported,
            "from_cache": trace["from_cache"],
            "llm_latency_ms": round(trace["llm_latency_ms"], 1),
            "latency_ms": round(latency, 1),
        })
        if i % 10 == 0:
            logger.info("generated %d/%d", i, len(examples))
    return records


# ------------------------------------------------------- refusal simulation
def final_refusal(rec: dict, min_score: float | None, max_ratio: float | None) -> str | None:
    """Refusal code the pipeline would return for this record with given thresholds."""
    code = rec["base_refusal_code"]
    if code in ("no_articles", "intent_other_low_confidence"):
        return code
    if min_score is not None and (rec["top_score"] is None or rec["top_score"] < min_score):
        return "low_retrieval_score"  # pre-LLM check wins over anything the model said
    if code:
        return code
    if max_ratio is not None and rec["n_claims"] and rec["n_unsupported"] / rec["n_claims"] > max_ratio:
        return "unsupported_content"
    return None


def _ratio(num: float, den: float) -> float | None:
    return round(num / den, 4) if den else None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    idx = min(len(values) - 1, max(0, round(q / 100 * (len(values) - 1))))
    return round(values[idx], 1)


def compute_metrics(records: list[dict], min_score: float | None, max_ratio: float | None) -> dict:
    """All generation metrics for ``records`` under the given refusal thresholds."""
    codes = [final_refusal(r, min_score, max_ratio) for r in records]
    refused = [c is not None for c in codes]
    should_refuse = [not r["answerable"] for r in records]

    tp = sum(a and b for a, b in zip(refused, should_refuse))
    fp = sum(a and not b for a, b in zip(refused, should_refuse))
    fn = sum(not a and b for a, b in zip(refused, should_refuse))
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if precision and recall else 0.0
    )

    answered = [r for r, ref in zip(records, refused) if not ref]
    answered_ok = [r for r in answered if r["answerable"]]
    n_claims = sum(r["n_claims"] for r in answered)
    n_unsup = sum(r["n_unsupported"] for r in answered)
    cited = [(c, r) for r in answered_ok for c in r["citations"]]
    raw_cited = sum(len(r["raw_citations"]) for r in answered)
    invalid = sum(len(r["invalid_citations"]) for r in answered)
    answerable = [r for r in records if r["answerable"]]
    fresh_latency = [r["llm_latency_ms"] for r in records if r["raw_response"] is not None and not r["from_cache"]]

    return {
        "n": len(records),
        "n_answerable": len(answerable),
        "n_unanswerable": len(records) - len(answerable),
        "n_answered": len(answered),
        # Refusal: positive class = "should refuse" (unanswerable request).
        "refusal_precision": precision,
        "refusal_recall": recall,
        "refusal_f1": f1,
        "answer_rate_answerable": _ratio(sum(1 for r in answered if r["answerable"]), len(answerable)),
        # Groundedness of delivered drafts (raw model output, before removing sentences).
        "groundedness_rate": _ratio(sum(1 for r in answered if r["n_unsupported"] == 0), len(answered)),
        "sentence_support_rate": _ratio(n_claims - n_unsup, n_claims),
        # Final delivered text re-checked by the judge method (e.g. NLI on Colab).
        "judge_groundedness_rate": _ratio(sum(1 for r in answered if r["judge_grounded"]), len(answered)),
        # Citations (answerable delivered drafts): cited id is among expected relevant articles.
        "citation_accuracy": _ratio(sum(1 for c, r in cited if c in r["expected_kb_ids"]), len(cited)),
        "citation_coverage": _ratio(sum(1 for r in answered if r["citations"]), len(answered)),
        "citation_validity_raw": _ratio(raw_cited - invalid, raw_cited),
        "retrieval_hit_rate": _ratio(
            sum(1 for r in answerable if set(r["expected_kb_ids"]) & set(r["retrieved_kb_ids"])), len(answerable)
        ),
        "refusal_reasons": dict(Counter(c or "answered" for c in codes)),
        "llm_latency_ms_p50": _percentile(fresh_latency, 50),
        "llm_latency_ms_p95": _percentile(fresh_latency, 95),
        # Draft step incl. groundedness check (cached LLM answers make this look faster).
        "draft_latency_ms_p95": _percentile([r["latency_ms"] for r in records], 95),
    }


def tune_thresholds(
    records: list[dict],
    ratio_grid: tuple[float | None, ...] = (None, 0.5, 0.34, 0.2, 0.0),
) -> dict:
    """Pick refusal thresholds on dev records.

    Objective: max refusal F1, tie-break by groundedness rate, then by answer
    rate on answerable requests. Score thresholds are midpoints between
    neighbouring observed top retrieval scores. Grids go from permissive to
    strict, so on a full tie the most permissive thresholds win.
    """
    scores = sorted({round(r["top_score"], 6) for r in records if r["top_score"] is not None})
    score_grid: list[float | None] = [None] + [(a + b) / 2 for a, b in zip(scores, scores[1:])]
    best, best_key = {"min_retrieval_score": None, "max_unsupported_ratio": None}, None
    for s in score_grid:
        for u in ratio_grid:
            m = compute_metrics(records, s, u)
            key = (m["refusal_f1"] or 0.0, m["groundedness_rate"] or 0.0, m["answer_rate_answerable"] or 0.0)
            if best_key is None or key > best_key:
                best_key = key
                best = {"min_retrieval_score": None if s is None else round(s, 4), "max_unsupported_ratio": u}
    return best


def pick_examples(records: list[dict], n: int = 3) -> dict[str, list[dict]]:
    """Good and bad drafts for the presentation / error analysis."""
    good = [r for r in records if r["answerable"] and not r["base_refusal_code"] and r["n_unsupported"] == 0
            and r["citations"] and set(r["citations"]) <= set(r["expected_kb_ids"])]
    hallucinated = [r for r in records if r["n_unsupported"] > 0]
    answered_unanswerable = [r for r in records if not r["answerable"] and not r["base_refusal_code"]]
    false_refusals = [r for r in records if r["answerable"] and r["base_refusal_code"]]
    return {
        "good": good[:n],
        "unsupported_sentences": hallucinated[:n],
        "answered_unanswerable": answered_unanswerable[:n],
        "false_refusals": false_refusals[:n],
    }


# --------------------------------------------------------------------- run
def run_eval_generation(
    gen_cfg: dict | None = None,
    llm_cfg: dict | None = None,
    write: bool = True,
    llm: LLMClient | None = None,
) -> dict:
    """Run the generation eval and (optionally) write metrics + predictions.

    CLI hook for ``python -m triage.cli eval-generation``. Returns the report dict.
    Pass an already loaded ``llm`` to avoid loading the model twice (Colab).
    """
    set_seed(SEED)
    gen_cfg = merge_cfg(gen_cfg if gen_cfg is not None else load_config("generation"))
    llm_cfg = resolve_llm_config(llm_cfg if llm_cfg is not None else load_config("llm"))
    eval_cfg = {
        "eval_path": "data/eval/generation_eval.jsonl",
        "kb_path": "tests/fixtures/generation_kb_sample.jsonl",
        "retriever": "simple_bm25",
        "top_k": 3,
        "report_split": "test",
        "judge_method": None,
        "metrics_dir": "reports/metrics",
        "predictions_dir": "reports/generation",
        **(gen_cfg.get("eval") or {}),
    }

    examples = load_eval_set(eval_cfg["eval_path"])
    articles = load_kb_articles(eval_cfg["kb_path"])
    kb_by_id = {a.kb_id: a for a in articles}
    retriever = build_retriever(eval_cfg["retriever"], eval_cfg["kb_path"], articles)

    raw_cfg = copy.deepcopy(gen_cfg)
    raw_cfg["refusal"]["min_retrieval_score"] = None
    raw_cfg["refusal"]["max_unsupported_ratio"] = None
    generator = DraftGenerator(llm or LLMClient.from_config(llm_cfg), raw_cfg)
    judge = eval_cfg["judge_method"] or gen_cfg["groundedness"].get("method", "lexical")

    records = run_records(examples, generator, retriever, kb_by_id, eval_cfg["top_k"], judge)

    split = eval_cfg["report_split"]
    test = [r for r in records if r["split"] == split] or records
    dev = [r for r in records if r["split"] == "dev"]
    cfg_thr = gen_cfg["refusal"]
    tuned = tune_thresholds(dev) if dev else None

    report = {
        "task": "generation",
        "model": generator.llm.name,
        "config": {"llm": llm_cfg, "generation": gen_cfg, "eval": eval_cfg, "judge_method": judge},
        "seed": SEED,
        "git_commit": git_commit(),
        "split": split,
        "metrics": compute_metrics(test, cfg_thr.get("min_retrieval_score"), cfg_thr.get("max_unsupported_ratio")),
        "tuned_thresholds_on_dev": tuned,
        "metrics_with_tuned_thresholds": (
            compute_metrics(test, tuned["min_retrieval_score"], tuned["max_unsupported_ratio"]) if tuned else None
        ),
        "metrics_dev": compute_metrics(dev, cfg_thr.get("min_retrieval_score"), cfg_thr.get("max_unsupported_ratio"))
        if dev else None,
    }

    if write:
        metrics_path = resolve_path(eval_cfg["metrics_dir"]) / f"generation_{generator.llm.name}.json"
        preds_path = resolve_path(eval_cfg["predictions_dir"]) / f"predictions_{generator.llm.name}.jsonl"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        preds_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        with preds_path.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        report["paths"] = {"metrics": str(metrics_path), "predictions": str(preds_path)}
    report["records"] = records  # in-memory only (not written into the metrics json)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate draft generation")
    parser.add_argument("--backend", choices=["mock", "cache", "transformers"], help="override llm backend")
    parser.add_argument("--profile", help="llm profile from configs/llm.yaml (e.g. fast)")
    parser.add_argument("--method", choices=list(groundedness.METHODS), help="pipeline groundedness method")
    parser.add_argument("--judge", choices=list(groundedness.METHODS), help="groundedness method for metrics")
    parser.add_argument("--retriever", choices=["simple_bm25", "p4"])
    parser.add_argument("--kb", help="KB jsonl path")
    parser.add_argument("--eval-path", help="eval set jsonl path")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    llm_cfg = load_config("llm")
    if args.backend:
        llm_cfg["backend"] = args.backend
    if args.profile:
        llm_cfg["profile"] = args.profile
    gen_cfg = merge_cfg(load_config("generation"))
    gen_cfg.setdefault("eval", {})
    if args.method:
        gen_cfg["groundedness"]["method"] = args.method
    for key, value in (("judge_method", args.judge), ("retriever", args.retriever),
                       ("kb_path", args.kb), ("eval_path", args.eval_path)):
        if value:
            gen_cfg["eval"][key] = value

    report = run_eval_generation(gen_cfg, llm_cfg, write=not args.no_write)
    report.pop("records")
    print(json.dumps({k: report[k] for k in ("model", "split", "metrics", "tuned_thresholds_on_dev",
                                             "metrics_with_tuned_thresholds")}, indent=2))
    if "paths" in report:
        print(f"Written: {report['paths']}")


if __name__ == "__main__":
    main()
