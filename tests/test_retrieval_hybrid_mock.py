"""Dense / hybrid / rerank code paths with fake models (no torch, no downloads)."""

from __future__ import annotations

import zlib

import numpy as np
import pytest

import triage.retrieval.dense as dense_module
import triage.retrieval.rerank as rerank_module
from triage.retrieval import Retriever
from triage.retrieval.text import tokenize
from triage.utils import load_config

DIM = 256


def _bow(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    for tok in tokenize(text):
        v[zlib.crc32(tok.encode()) % DIM] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


class FakeEncoder:
    """Bag-of-words 'embeddings' with the same interface as DenseEncoder."""

    instances = 0

    def __init__(self, cfg):
        FakeEncoder.instances += 1
        self._query_cache = {}

    def encode_passages(self, texts):
        return np.stack([_bow(t) for t in texts])

    def encode_queries(self, queries):
        return np.stack([_bow(q) for q in queries])


class FakeReranker:
    def __init__(self, cfg):
        self._cache = {}

    def score(self, query, passages):
        q = _bow(query)
        return np.asarray([1 / (1 + np.exp(-10 * (float(_bow(p) @ q) - 0.2))) for p in passages])


@pytest.fixture()
def fake_models(monkeypatch):
    monkeypatch.setattr(dense_module, "dense_available", lambda: True)
    monkeypatch.setattr(dense_module, "DenseEncoder", FakeEncoder)
    monkeypatch.setattr(rerank_module, "CrossEncoderReranker", FakeReranker)
    FakeEncoder.instances = 0


@pytest.mark.parametrize("method", ["dense", "hybrid"])
def test_dense_and_hybrid_scores_in_unit_interval(fake_models, method):
    r = Retriever.load({**load_config("retrieval"), "method": method})
    assert r.cfg["method"] == method
    hits = r.search("someone stole my phone, block the sim", k=5)
    assert len(hits) == 5
    assert all(0.0 <= h.score <= 1.0 for h in hits)
    items = r.score_all("someone stole my phone, block the sim")
    assert {"bm25", "dense"} <= set(items[0])
    if method == "hybrid":
        assert "rrf" in items[0]
        # list is ordered by RRF
        assert [it["rrf"] for it in items] == sorted((it["rrf"] for it in items), reverse=True)


def test_rerank_reorders_top_n_and_reports_probabilities(fake_models):
    cfg = {**load_config("retrieval"), "method": "hybrid", "rerank": {**load_config("retrieval")["rerank"], "enabled": True, "top_n": 10}}
    r = Retriever.load(cfg)
    items = r.score_all("my voicemail password does not work")
    top = items[:10]
    assert [it["rerank"] for it in top] == sorted((it["rerank"] for it in top), reverse=True)
    assert all(it["score"] == 0.0 for it in items[10:])  # not reranked -> score 0
    assert all(0.0 <= it["score"] <= 1.0 for it in items)
    assert r.name == "hybrid_intent_rerank"


def test_intent_prior_decides_rerank_pool(fake_models):
    cfg = load_config("retrieval")
    r = Retriever.load(
        {**cfg, "method": "hybrid", "rerank": {**cfg["rerank"], "enabled": True, "top_n": 5},
         "use_intent_filter": True, "intent_filter": {"mode": "filter"}}
    )
    items = r.score_all("my bill is too high", intent="roaming")
    assert all(it["intent"] == "roaming" for it in items[:5])  # the 5 reranked candidates are roaming articles
    assert all(it["score"] == 0.0 for it in items[5:])


def test_with_overrides_reuses_loaded_encoder(fake_models):
    r = Retriever.load({**load_config("retrieval"), "method": "hybrid"})
    assert FakeEncoder.instances == 1
    r.with_overrides(hybrid={"weights": {"bm25": 0.5, "dense": 1.0}})
    r.with_overrides(index_fields={"title": 1, "symptoms": 1, "steps": 1})
    r.with_overrides(method="dense", use_intent_filter=False)
    assert FakeEncoder.instances == 1
    r.with_overrides(dense={"model": "intfloat/e5-base-v2"})
    assert FakeEncoder.instances == 2
