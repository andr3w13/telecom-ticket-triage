import json

import pytest

from triage.generation.evaluate import (
    compute_metrics,
    final_refusal,
    load_eval_set,
    pick_examples,
    run_eval_generation,
    tune_thresholds,
)
from triage.generation.kb_utils import SimpleBM25, load_kb_articles
from triage.utils import load_config

EVAL_PATH = "data/eval/generation_eval.jsonl"
FIXTURE_KB = "tests/fixtures/generation_kb_sample.jsonl"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("TRIAGE_LLM_BACKEND", "TRIAGE_LLM_PROFILE", "TRIAGE_LLM_MODEL_ID"):
        monkeypatch.delenv(var, raising=False)


def test_eval_set_is_consistent():
    rows = load_eval_set(EVAL_PATH)
    kb_ids = {a.kb_id for a in load_kb_articles(FIXTURE_KB)}
    assert len({r["id"] for r in rows}) == len(rows)
    answerable = [r for r in rows if r["answerable"]]
    assert len(answerable) >= 40
    assert len(rows) - len(answerable) >= 50
    for r in rows:
        assert r["split"] in ("dev", "test")
        assert r["text"].strip()
        if r["answerable"]:
            assert r["expected_kb_ids"] and set(r["expected_kb_ids"]) <= kb_ids
        else:
            assert r["expected_kb_ids"] == []


def test_fixture_kb_matches_schema():
    articles = load_kb_articles(FIXTURE_KB)
    assert 8 <= len(articles) <= 12
    taxonomy = load_config("taxonomy")["intents"]
    for a in articles:
        assert a.intent in taxonomy
        assert set(a.sub_intents) <= set(taxonomy[a.intent])
        assert a.steps


def test_simple_bm25_finds_relevant_article():
    articles = load_kb_articles(FIXTURE_KB)
    hits = SimpleBM25(articles).search("my phone asks for a PUK code", k=3)
    assert hits[0].kb_id == "KB-007"


def _rec(answerable, score, code=None, n_claims=2, n_unsup=0, citations=("KB-001",), expected=("KB-001",)):
    return {
        "answerable": answerable, "top_score": score, "base_refusal_code": code,
        "n_claims": n_claims, "n_unsupported": n_unsup, "citations": list(citations),
        "raw_citations": list(citations), "invalid_citations": [], "expected_kb_ids": list(expected),
        "retrieved_kb_ids": ["KB-001"], "judge_grounded": n_unsup == 0, "raw_response": "x",
        "from_cache": False, "llm_latency_ms": 10.0, "latency_ms": 12.0,
    }


def test_final_refusal_order():
    assert final_refusal(_rec(True, 0.1), 0.5, None) == "low_retrieval_score"
    assert final_refusal(_rec(True, 0.9, code="model_refused"), 0.5, None) == "model_refused"
    assert final_refusal(_rec(True, 0.9, n_claims=2, n_unsup=1), None, 0.34) == "unsupported_content"
    assert final_refusal(_rec(True, 0.9), 0.5, 0.34) is None


def test_metrics_and_tuning():
    records = [
        _rec(True, 0.9), _rec(True, 0.8),
        _rec(False, 0.2, citations=(), expected=()), _rec(False, 0.1, code="model_refused", citations=(), expected=()),
    ]
    m = compute_metrics(records, None, None)
    assert m["refusal_precision"] == 1.0 and m["refusal_recall"] == 0.5
    tuned = tune_thresholds(records)
    m2 = compute_metrics(records, tuned["min_retrieval_score"], tuned["max_unsupported_ratio"])
    assert m2["refusal_f1"] == 1.0 and m2["answer_rate_answerable"] == 1.0
    assert m2["citation_accuracy"] == 1.0


def test_run_eval_with_mock_writes_report(tmp_path):
    gen_cfg = load_config("generation")
    gen_cfg["eval"] = {**gen_cfg["eval"], "metrics_dir": str(tmp_path / "metrics"),
                       "predictions_dir": str(tmp_path / "preds")}
    report = run_eval_generation(gen_cfg, {"backend": "mock"})
    path = tmp_path / "metrics" / "generation_mock.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    for key in ("task", "model", "config", "seed", "git_commit", "metrics"):
        assert key in saved
    assert saved["task"] == "generation" and saved["seed"] == 42
    m = saved["metrics"]
    for key in ("groundedness_rate", "citation_accuracy", "refusal_precision", "refusal_recall"):
        assert m[key] is None or 0.0 <= m[key] <= 1.0
    assert (tmp_path / "preds" / "predictions_mock.jsonl").exists()
    examples = pick_examples(report["records"])
    assert examples["good"]
