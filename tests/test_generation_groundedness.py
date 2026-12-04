import pytest

from triage.generation import check
from triage.generation.groundedness import score_sentences
from triage.generation.kb_utils import load_kb_articles
from triage.generation.text import (
    extract_citations,
    is_claim,
    keep_citations,
    split_sentences,
    strip_citations,
)

FIXTURE_KB = "tests/fixtures/generation_kb_sample.jsonl"


@pytest.fixture
def kb():
    return {a.kb_id: a for a in load_kb_articles(FIXTURE_KB)}


def test_extract_and_strip_citations():
    text = "Restart the phone [KB-001]. Check APN [KB-002, KB-001]."
    assert extract_citations(text) == ["KB-001", "KB-002"]
    assert strip_citations(text) == "Restart the phone. Check APN."


def test_keep_citations_drops_unknown_ids():
    assert keep_citations("Do X [KB-001, KB-999].", {"KB-001"}) == "Do X [KB-001]."
    assert keep_citations("Do X [KB-999].", {"KB-001"}) == "Do X."


def test_split_sentences_keeps_numbered_steps_and_trailing_citations():
    text = "Sorry about that. [KB-001]\n1. Restart the phone.\n2. Turn on airplane mode. [KB-001] Then wait."
    sentences = split_sentences(text)
    assert sentences[0] == "Sorry about that. [KB-001]"
    assert sentences[1] == "1. Restart the phone."
    assert sentences[2].startswith("2. Turn on airplane mode.") and sentences[2].endswith("[KB-001]")
    assert sentences[3] == "Then wait."


def test_courtesy_is_not_a_claim():
    assert not is_claim("Thank you for contacting Union Mobile.")
    assert not is_claim("I'm sorry to hear that.")
    assert is_claim("Restart the phone.")
    assert is_claim("Thanks! [KB-001]")


def test_lexical_supported_draft(kb):
    draft = (
        "Thank you for reaching out. Please turn airplane mode on for 10 seconds and then turn it off [KB-001]. "
        "Restart the phone [KB-001]."
    )
    grounded, unsupported = check(draft, [kb["KB-001"]], method="lexical")
    assert grounded and unsupported == []


def test_lexical_detects_hallucination(kb):
    draft = "Restart the phone [KB-001]. You will receive a free month of unlimited premium streaming."
    grounded, unsupported = check(draft, [kb["KB-001"]], method="lexical")
    assert not grounded
    assert unsupported == ["You will receive a free month of unlimited premium streaming."]


def test_strict_numbers_catch_invented_values(kb):
    ok, _ = check("Turn airplane mode on for 10 seconds [KB-001].", [kb["KB-001"]], method="lexical")
    bad, unsupported = check("Turn airplane mode on for 45 seconds [KB-001].", [kb["KB-001"]], method="lexical")
    assert ok and not bad and len(unsupported) == 1


def test_best_article_is_reported(kb):
    verdicts = score_sentences(["Dial *86 to call voicemail."], [kb["KB-001"], kb["KB-010"]], "lexical")
    assert verdicts[0].supported and verdicts[0].best_kb_id == "KB-010"


def test_nli_falls_back_to_lexical_without_torch(kb):
    try:
        import torch  # noqa: F401

        pytest.skip("torch installed: NLI would download and run a real model")
    except ImportError:
        pass
    grounded, _ = check("Restart the phone [KB-001].", [kb["KB-001"]], method="nli")
    assert grounded


def test_no_articles_means_unsupported():
    grounded, unsupported = check("Restart the phone.", [], method="lexical")
    assert not grounded and unsupported


def test_unknown_method():
    with pytest.raises(ValueError):
        check("x y z", [], method="magic")
