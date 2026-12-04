import pytest

from triage.generation import DraftGenerator, LLMClient, LLMUnavailableError
from triage.generation.kb_utils import load_kb_articles
from triage.schemas import Draft, Prediction

FIXTURE_KB = "tests/fixtures/generation_kb_sample.jsonl"
CFG = {
    "refusal": {"min_retrieval_score": 0.3, "max_unsupported_ratio": 0.34, "other_intent_min_confidence": 0.6},
    "groundedness": {"method": "lexical"},
    "postprocess": {"unsupported_action": "remove", "auto_cite": True},
}


class FakeLLM(LLMClient):
    """Returns a canned answer and records calls."""

    def __init__(self, response: str | Exception) -> None:
        super().__init__(backend="mock")
        self.response = response
        self.calls = 0

    def generate(self, messages, **kwargs):
        self.calls += 1
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


@pytest.fixture
def kb():
    return {a.kb_id: a for a in load_kb_articles(FIXTURE_KB)}


def make(response, cfg=CFG):
    llm = FakeLLM(response)
    return DraftGenerator(llm, cfg), llm


def test_grounded_draft_with_valid_citations(kb):
    gen, _ = make("Sorry for the trouble. Restart the phone [KB-001]. Turn airplane mode on for 10 seconds "
                  "and then turn it off [KB-001].")
    draft = gen.generate("slow internet", None, [kb["KB-001"]], [0.9])
    assert isinstance(draft, Draft)
    assert not draft.refused and draft.grounded
    assert draft.citations == ["KB-001"]
    assert draft.unsupported_sentences == []


def test_invalid_citation_is_replaced_by_supporting_article(kb):
    gen, _ = make("Restart the phone [KB-777]. Check the remaining high-speed data allowance in the app [KB-001].")
    draft, trace = gen.generate_with_trace("slow internet", None, [kb["KB-001"]], [0.9])
    assert trace["invalid_citations"] == ["KB-777"]
    assert "KB-777" not in draft.text
    assert draft.citations == ["KB-001"]
    assert draft.text.startswith("Restart the phone [KB-001].")


def test_single_unsupported_sentence_is_removed(kb):
    gen, _ = make(
        "Restart the phone [KB-001]. Turn airplane mode on and off [KB-001]. "
        "Check the remaining data allowance in the app [KB-001]. "
        "We will also give you a free month of premium streaming."
    )
    draft = gen.generate("slow internet", None, [kb["KB-001"]], [0.9])
    assert not draft.refused
    assert "streaming" not in draft.text
    assert draft.unsupported_sentences == ["We will also give you a free month of premium streaming."]


def test_mark_mode_keeps_unsupported_sentence(kb):
    cfg = {**CFG, "postprocess": {"unsupported_action": "mark", "auto_cite": False}}
    gen, _ = make("Restart the phone [KB-001]. Restart the phone again [KB-001]. "
                  "Turn airplane mode on [KB-001]. Your bill will be cut in half.", cfg)
    draft = gen.generate("slow internet", None, [kb["KB-001"]], [0.9])
    assert "[UNVERIFIED] Your bill will be cut in half." in draft.text
    assert not draft.grounded


def test_too_many_unsupported_sentences_refuse(kb):
    gen, _ = make("Dial 911 now. Your bill will be cut in half. Restart the phone [KB-001].")
    draft = gen.generate("slow internet", None, [kb["KB-001"]], [0.9])
    assert draft.refused and draft.refusal_reason.startswith("unsupported_content")
    assert len(draft.unsupported_sentences) == 2
    assert "L2" in draft.refusal_reason


def test_model_refusal_marker(kb):
    gen, _ = make("INSUFFICIENT_CONTEXT")
    draft = gen.generate("home tv?", None, [kb["KB-001"]], [0.9])
    assert draft.refused and draft.refusal_reason.startswith("model_refused")


def test_no_articles_refuses_without_llm_call():
    gen, llm = make("anything")
    draft = gen.generate("slow internet", None, [], [])
    assert draft.refused and draft.refusal_reason.startswith("no_articles")
    assert llm.calls == 0


def test_low_retrieval_score_refuses_without_llm_call(kb):
    gen, llm = make("anything")
    draft = gen.generate("slow internet", None, [kb["KB-001"]], [0.1])
    assert draft.refused and draft.refusal_reason.startswith("low_retrieval_score")
    assert llm.calls == 0


def test_intent_other_low_confidence_refuses(kb):
    gen, llm = make("anything")
    draft = gen.generate("hi", None, [kb["KB-001"]], [0.9], intent=Prediction(label="other", confidence=0.4))
    assert draft.refused and draft.refusal_reason.startswith("intent_other_low_confidence")
    assert llm.calls == 0


def test_llm_unavailable_gives_refused_draft(kb):
    gen, _ = make(LLMUnavailableError("no GPU"))
    draft = gen.generate("slow internet", None, [kb["KB-001"]], [0.9])
    assert draft.refused and draft.refusal_reason.startswith("llm_unavailable")


def test_courtesy_only_answer_refused(kb):
    gen, _ = make("Thank you for contacting us. Have a nice day!")
    draft = gen.generate("slow internet", None, [kb["KB-001"]], [0.9])
    assert draft.refused and draft.refusal_reason.startswith("no_grounded_content")


def test_auto_cite_adds_citation(kb):
    gen, _ = make("Dial *86 to call voicemail from the phone.")
    draft = gen.generate("voicemail", None, [kb["KB-001"], kb["KB-010"]], [0.9, 0.8])
    assert draft.text == "Dial *86 to call voicemail from the phone [KB-010]."
    assert draft.citations == ["KB-010"]


def test_mock_backend_end_to_end(kb):
    gen = DraftGenerator(LLMClient(backend="mock"), CFG)
    draft = gen.generate(
        "my phone asks for a PUK code, sim locked",
        [{"speaker": "agent", "text": "How can I help?"}],
        [kb["KB-007"], kb["KB-003"]],
        [0.95, 0.5],
    )
    assert not draft.refused and draft.grounded
    assert draft.citations == ["KB-007"]


def test_predict_returns_dict(kb):
    gen = DraftGenerator(LLMClient(backend="mock"), CFG)
    out = gen.predict("sim locked puk code", None, articles=[kb["KB-007"]], retrieval_scores=[0.9])
    assert set(out) >= {"text", "citations", "grounded", "refused", "refusal_reason"}


def test_from_config_uses_project_configs():
    gen = DraftGenerator.from_config(llm_cfg={"backend": "mock"})
    assert gen.llm.backend == "mock"
    assert gen.cfg["groundedness"]["method"] in ("lexical", "nli", "hybrid")
