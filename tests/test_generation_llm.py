import json

import pytest

from triage.generation.llm import (
    LLMClient,
    LLMUnavailableError,
    cache_key,
    mock_generate,
    resolve_llm_config,
)
from triage.generation.prompts import build_messages
from triage.generation.kb_utils import load_kb_articles

FIXTURE_KB = "tests/fixtures/generation_kb_sample.jsonl"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("TRIAGE_LLM_BACKEND", "TRIAGE_LLM_PROFILE", "TRIAGE_LLM_MODEL_ID"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def kb():
    return {a.kb_id: a for a in load_kb_articles(FIXTURE_KB)}


def test_mock_is_deterministic_and_cites_article(kb):
    messages = build_messages("my mobile internet is very slow", None, [kb["KB-001"], kb["KB-005"]])
    first = LLMClient(backend="mock").generate(messages)
    second = LLMClient(backend="mock").generate(messages)
    assert first == second
    assert "[KB-001]" in first


def test_mock_refuses_without_overlap(kb):
    messages = build_messages("do you sell home TV packages with sports channels?", None, [kb["KB-007"]])
    assert mock_generate(messages) == "INSUFFICIENT_CONTEXT"


def test_mock_refuses_without_articles():
    assert mock_generate(build_messages("slow internet", None, [])) == "INSUFFICIENT_CONTEXT"


def test_cache_key_depends_on_inputs():
    msgs = [{"role": "user", "content": "hi"}]
    assert cache_key("m", msgs, {"t": 0}) == cache_key("m", msgs, {"t": 0})
    assert cache_key("m", msgs, {"t": 0}) != cache_key("m2", msgs, {"t": 0})
    assert cache_key("m", msgs, {"t": 0}) != cache_key("m", msgs, {"t": 1})


def test_cache_backend_replays_cached_answer(tmp_path):
    client = LLMClient(backend="cache", model_id="org/model", cache_dir=tmp_path)
    msgs = [{"role": "user", "content": "hello"}]
    key = cache_key("org/model", msgs, client.params)
    (tmp_path / f"{key}.json").write_text(json.dumps({"response": "cached answer"}), encoding="utf-8")
    assert client.generate(msgs) == "cached answer"
    assert client.last_from_cache


def test_cache_backend_falls_back_to_mock_on_miss(tmp_path):
    client = LLMClient(backend="cache", model_id="org/model", cache_dir=tmp_path)
    assert client.generate([{"role": "user", "content": "x"}]) == "INSUFFICIENT_CONTEXT"
    assert not client.last_from_cache


def test_transformers_without_gpu_is_unavailable(tmp_path):
    client = LLMClient(backend="transformers", model_id="org/model", cache_dir=tmp_path)
    with pytest.raises(LLMUnavailableError):
        client.generate([{"role": "user", "content": "x"}])


def test_from_config_profile_and_env(monkeypatch):
    cfg = {"backend": "mock", "model_id": "big", "profiles": {"fast": {"model_id": "small"}}}
    assert resolve_llm_config(cfg)["model_id"] == "big"
    monkeypatch.setenv("TRIAGE_LLM_PROFILE", "fast")
    monkeypatch.setenv("TRIAGE_LLM_BACKEND", "cache")
    resolved = resolve_llm_config(cfg)
    assert resolved["model_id"] == "small" and resolved["backend"] == "cache"
    client = LLMClient.from_config(cfg)
    assert client.backend == "cache" and client.model_id == "small"


def test_unknown_backend_rejected():
    with pytest.raises(ValueError):
        LLMClient(backend="openai")


def test_real_config_loads():
    from triage.utils import load_config

    client = LLMClient.from_config(load_config("llm"))
    assert client.backend in ("mock", "cache", "transformers")
