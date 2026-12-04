import pytest
from fastapi.testclient import TestClient

from triage.api import main
from triage.api.validation import InputError, is_probably_english, validate_context, validate_text
from triage.schemas import Draft, Prediction, Route, TriageResult


@pytest.fixture
def client():
    main.app.dependency_overrides.clear()
    yield TestClient(main.app, raise_server_exceptions=False)
    main.app.dependency_overrides.clear()


def _fake_result() -> TriageResult:
    p = Prediction(label="mobile_data", confidence=0.9)
    return TriageResult(
        intent=p, sub_intent=p, sentiment=p, urgency=p,
        route=Route(queue="L1_data", priority="P2", sla_minutes=60),
        draft=Draft(refused=True, refusal_reason="llm_unavailable: no GPU. Recommend escalation to L2 support."),
    )


class FakePipeline:
    def __init__(self, exc: Exception | None = None):
        self.exc = exc
        self.calls = []

    def run(self, text, context=None):
        self.calls.append((text, context))
        if self.exc:
            raise self.exc
        return _fake_result()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_triage_happy_path_with_real_pipeline(client):
    r = client.post("/triage", json={"text": "My internet is slow", "context": [
        {"speaker": "agent", "text": "How can I help?"}]})
    assert r.status_code == 200
    body = r.json()
    assert {"intent", "route", "articles", "draft", "latency_ms"} <= set(body)


def test_llm_unavailable_still_returns_result(client):
    main.app.dependency_overrides[main.get_pipeline] = lambda: FakePipeline()
    r = client.post("/triage", json={"text": "My internet is slow"})
    assert r.status_code == 200
    assert r.json()["draft"]["refused"] is True
    assert r.json()["draft"]["refusal_reason"].startswith("llm_unavailable")


@pytest.mark.parametrize(
    "payload, status, code",
    [
        ({"text": "   "}, 422, "empty_message"),
        ({"text": "x" * 5000}, 413, "message_too_long"),
        ({"text": "Мой интернет очень медленный с понедельника"}, 422, "non_english"),
        ({"text": "mi internet no funciona desde el lunes en mi telefono"}, 422, "non_english"),
        ({"text": "12345 !!!"}, 422, "no_text_content"),
        ({"text": "slow internet", "context": [{"speaker": "robot", "text": "hi"}]}, 422, "invalid_context"),
        ({}, 422, "invalid_request"),
        ({"text": 123}, 422, "invalid_request"),
    ],
)
def test_input_errors(client, payload, status, code):
    main.app.dependency_overrides[main.get_pipeline] = lambda: FakePipeline()
    r = client.post("/triage", json=payload)
    assert r.status_code == status
    assert r.json()["error"]["code"] == code


def test_pipeline_crash_returns_500(client):
    main.app.dependency_overrides[main.get_pipeline] = lambda: FakePipeline(RuntimeError("boom"))
    r = client.post("/triage", json={"text": "My internet is slow"})
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "internal_error"


def test_pipeline_unavailable_returns_503(client):
    def broken():
        raise main.PipelineUnavailable("model weights not found")

    main.app.dependency_overrides[main.get_pipeline] = broken
    r = client.post("/triage", json={"text": "My internet is slow"})
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "pipeline_unavailable"


def test_long_context_is_truncated(client):
    fake = FakePipeline()
    main.app.dependency_overrides[main.get_pipeline] = lambda: fake
    ctx = [{"speaker": "client", "text": f"turn {i}"} for i in range(30)]
    r = client.post("/triage", json={"text": "My internet is slow", "context": ctx})
    assert r.status_code == 200
    assert len(fake.calls[0][1]) == 20 and fake.calls[0][1][-1]["text"] == "turn 29"


def test_validation_helpers():
    assert is_probably_english("no signal 5G")
    assert is_probably_english("My phone says No Service since this morning")
    assert not is_probably_english("Мой телефон не работает")
    assert validate_text("  hi there  ") == "hi there"
    with pytest.raises(InputError):
        validate_text("")
    assert validate_context([{"speaker": "Agent", "text": " hi "}]) == [{"speaker": "agent", "text": "hi"}]
