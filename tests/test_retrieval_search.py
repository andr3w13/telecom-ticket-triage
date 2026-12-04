"""Retriever (BM25 path, intent filter, fallback), text helpers and metrics (P4). No torch needed."""

from __future__ import annotations

import numpy as np
import pytest

import triage.retrieval.dense as dense_module
from triage.retrieval import Retriever, build_query
from triage.retrieval.eval_candidates import mask_pii
from triage.retrieval.evaluate import evaluate, noisy_intents
from triage.retrieval.metrics import mrr_at_k, ranking_metrics, recall_at_k, refusal_stats, roc_auc, strict_recall_at_k
from triage.retrieval.retriever import ranks_from_scores, rrf_scores
from triage.retrieval.text import light_stem, tokenize
from triage.schemas import ArticleHit
from triage.utils import load_config


@pytest.fixture(scope="module")
def cfg() -> dict:
    return {**load_config("retrieval"), "method": "bm25"}


@pytest.fixture(scope="module")
def retriever(cfg) -> Retriever:
    return Retriever.load(cfg)


# ---------------------------------------------------------------- text helpers
@pytest.mark.parametrize(
    "word, stem",
    [("calls", "call"), ("dropped", "drop"), ("dropping", "drop"), ("charges", "charg"), ("charged", "charg"),
     ("charge", "charg"), ("texts", "text"), ("access", "access"), ("sim", "sim")],
)
def test_light_stem(word, stem):
    assert light_stem(word) == stem


def test_tokenize_drops_filler_but_keeps_negation():
    tokens = tokenize("Hi, I'm calling because my texts are NOT sending")
    assert "not" in tokens and "text" in tokens
    assert "hi" not in tokens and "calling" not in tokens


def test_build_query_uses_client_context_only_for_short_messages():
    ctx = [
        {"speaker": "client", "text": "my phone has no service"},
        {"speaker": "agent", "text": "Have you restarted it?"},
    ]
    qcfg = {"use_context": True, "context_speakers": ["client"], "max_context_turns": 3, "short_message_words": 8}
    assert build_query("yes, still nothing", ctx, qcfg) == "my phone has no service yes, still nothing"
    long_msg = "my internet has been very slow for three days on my phone"
    assert build_query(long_msg, ctx, qcfg) == long_msg
    assert build_query("yes", ctx, {**qcfg, "use_context": False}) == "yes"
    assert build_query("yes", None, qcfg) == "yes"


# ---------------------------------------------------------------- retriever
def test_load_accepts_p5_style_config(cfg):
    r = Retriever.load({**cfg, "kb_path": "kb/kb.jsonl"})
    assert len(r.articles) >= 80


def test_search_returns_article_hits_with_scores_in_unit_interval(retriever):
    hits = retriever.search("my phone was stolen, please block my sim", k=5)
    assert len(hits) == 5
    assert all(isinstance(h, ArticleHit) for h in hits)
    assert all(0.0 <= h.score <= 1.0 for h in hits)
    assert {"KB-098", "KB-100"} & {h.kb_id for h in hits[:2]}


@pytest.mark.parametrize(
    "query, expected",
    [
        ("my internet is super slow on 4G", "KB-016"),
        ("phone asks for a PUK code", "KB-065"),
        ("I want to keep my number when I switch to another provider", "KB-096"),
        ("how do I set up automatic payments", "KB-040"),
    ],
)
def test_bm25_finds_obvious_articles_in_top3(retriever, query, expected):
    assert expected in [h.kb_id for h in retriever.search(query, k=3)]


def test_empty_query_returns_nothing(retriever):
    assert retriever.search("   ") == []


def test_intent_boost_changes_order_not_scores(retriever):
    query = "my texts are not going through"
    plain = retriever.with_overrides(use_intent_filter=False).score_all(query)
    boosted = retriever.with_overrides(use_intent_filter=True, intent_filter={"mode": "boost", "boost": 0.3}).score_all(
        query, intent="messaging"
    )
    rank_plain = next(i for i, it in enumerate(plain) if it["intent"] == "messaging")
    rank_boost = next(i for i, it in enumerate(boosted) if it["intent"] == "messaging")
    assert rank_boost <= rank_plain
    scores_plain = {it["kb_id"]: it["score"] for it in plain}
    assert all(abs(scores_plain[it["kb_id"]] - it["score"]) < 1e-9 for it in boosted)


def test_intent_filter_mode_puts_intent_first_with_fallback(retriever):
    r = retriever.with_overrides(use_intent_filter=True, intent_filter={"mode": "filter"})
    hits = r.score_all("my bill is too high", intent="roaming")
    n_roaming = sum(a.intent == "roaming" for a in r.articles)
    assert all(it["intent"] == "roaming" for it in hits[:n_roaming])
    assert len(hits) == len(r.articles)  # other intents are still returned as fallback


def test_intent_filter_skips_other_and_unknown(retriever):
    r = retriever.with_overrides(use_intent_filter=True, intent_filter={"mode": "filter"})
    base = [it["kb_id"] for it in r.score_all("I lost my phone")]
    assert [it["kb_id"] for it in r.score_all("I lost my phone", intent="other")] == base
    assert [it["kb_id"] for it in r.score_all("I lost my phone", intent="not_an_intent")] == base


def test_dense_falls_back_to_bm25_without_sentence_transformers(cfg, monkeypatch):
    monkeypatch.setattr(dense_module, "dense_available", lambda: False)
    r = Retriever.load({**cfg, "method": "hybrid", "rerank": {"enabled": True}})
    assert r.cfg["method"] == "bm25"
    assert r.cfg["rerank"]["enabled"] is False
    assert r.search("no signal on my phone", k=3)


def test_dense_without_fallback_raises(cfg, monkeypatch):
    monkeypatch.setattr(dense_module, "dense_available", lambda: False)
    with pytest.raises(ImportError):
        Retriever.load({**cfg, "method": "dense", "fallback_to_bm25": False})


def test_unknown_method_raises(cfg):
    with pytest.raises(ValueError):
        Retriever.load({**cfg, "method": "magic"})


def test_predict_interface(retriever):
    out = retriever.predict("yes, still nothing", context=[{"speaker": "client", "text": "my phone has no service"}])
    assert "no service" in out["query"]
    assert len(out["articles"]) == retriever.top_k
    assert set(out["articles"][0]) == {"kb_id", "title", "score"}


def test_retriever_name(retriever):
    assert retriever.with_overrides(use_intent_filter=False).name == "bm25"
    assert retriever.with_overrides(use_intent_filter=True).name == "bm25_intent"


# ---------------------------------------------------------------- fusion
def test_ranks_and_rrf():
    ranks = ranks_from_scores(np.array([0.1, 0.9, 0.5]))
    assert ranks.tolist() == [2, 0, 1]
    fused = rrf_scores([np.array([0, 1, 2]), np.array([2, 1, 0])], [1.0, 1.0], k=60)
    assert fused[1] == pytest.approx(2 / 62)
    assert fused[0] == pytest.approx(fused[2])


# ---------------------------------------------------------------- metrics
def test_ranking_metrics():
    ranked = ["KB-003", "KB-001", "KB-002"]
    rel = {"KB-001", "KB-009"}
    assert recall_at_k(ranked, rel, 1) == 0.0
    assert recall_at_k(ranked, rel, 2) == 1.0
    assert strict_recall_at_k(ranked, rel, 3) == 0.5
    assert mrr_at_k(ranked, rel) == 0.5
    m = ranking_metrics([ranked, ["KB-009"]], [rel, rel], [1, 3])
    assert m["recall@1"] == 0.5 and m["recall@3"] == 1.0 and m["mrr@10"] == 0.75


def test_refusal_stats():
    assert roc_auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    stats = refusal_stats([0.9, 0.8, 0.7], [0.2, 0.3])
    assert stats["auroc"] == 1.0
    assert 0.3 < stats["suggested_threshold"] <= 0.7
    assert stats["balanced_accuracy"] == 1.0


def test_noisy_intents():
    examples = [{"intent": "billing"}] * 50
    intents = ["billing", "payment", "roaming"]
    assert noisy_intents(examples, 0.0, intents) == ["billing"] * 50
    assert all(i != "billing" for i in noisy_intents(examples, 1.0, intents))


def test_evaluate_on_small_set(retriever):
    examples = [
        {"id": "a", "query": "my phone was stolen", "context": [], "intent": "lost_stolen",
         "relevant_kb_ids": ["KB-098"], "answerable": True, "source": "paraphrase"},
        {"id": "b", "query": "my game keeps crashing", "context": [], "intent": "other",
         "relevant_kb_ids": [], "answerable": False, "source": "paraphrase"},
    ]
    metrics, preds = evaluate(retriever, examples, ks=[1, 5])
    assert metrics["n"] == 1 and metrics["n_unanswerable"] == 1
    assert metrics["recall@5"] == 1.0
    assert len(preds) == 2 and preds[0]["hit_rank"] is not None
    assert "auroc" in metrics["refusal"] and "p95_ms" in metrics["latency"]


# ---------------------------------------------------------------- PII masking
def test_mask_pii():
    text = "Hi Lorraine, my account PIN is 1234 and my number is 555-123-4567. Thank you, Alissa."
    masked = mask_pii(text)
    assert "Lorraine" not in masked and "Alissa" not in masked
    assert "1234" not in masked and "555" not in masked
    assert "<PIN>" in masked and "<PHONE>" in masked
