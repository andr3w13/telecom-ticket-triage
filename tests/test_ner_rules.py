from pathlib import Path

import pytest

from triage.ner import NERTagger
from triage.ner.train import run_eval_ner
from triage.schemas import Entity

FIXTURE = Path(__file__).parent / "fixtures" / "ner_attributes_sample.jsonl"


@pytest.fixture(scope="module")
def tagger():
    return NERTagger.load({"backend": "rules"})


def _pairs(ents):
    return [(e.text, e.label) for e in ents]


@pytest.mark.parametrize("text, expected", [
    ("my internet has been super slow since monday on my iphone 13",
     [("internet", "SERVICE"), ("monday", "TIME_PERIOD"), ("iphone 13", "DEVICE")]),
    ("I need 5G LTE in New York on my Galaxy S22 Ultra",
     [("5G LTE", "NETWORK_TECH"), ("New York", "LOCATION"), ("Galaxy S22 Ultra", "DEVICE")]),
    ("charged $1,200.50 for 3 GB on the 10GB data plan",
     [("$1,200.50", "AMOUNT"), ("3 GB", "AMOUNT"), ("10GB data plan", "PLAN")]),
    ("no wi-fi calling for 2 weeks straight", [("wi-fi calling", "NETWORK_TECH"), ("2 weeks straight", "TIME_PERIOD")]),
    ("what is my phone number?", []),  # excluded phrase
    ("it doesn't work at all", []),
])
def test_rules_examples(tagger, text, expected):
    assert _pairs(tagger.predict(text)) == expected


def test_rules_return_entities_with_valid_offsets(tagger):
    text = "Roaming in Canada costs 10 dollars a day on my prepaid plan"
    ents = tagger.predict(text)
    assert all(isinstance(e, Entity) for e in ents)
    for e in ents:
        assert text[e.start:e.end] == e.text
    assert ("prepaid plan", "PLAN") in _pairs(ents)


def test_empty_input(tagger):
    assert tagger.predict("") == []
    assert tagger.predict("   ") == []


def test_model_backend_falls_back_to_rules(tmp_path):
    t = NERTagger.load({"backend": "model", "model_dir": str(tmp_path / "missing")})
    assert t.backend == "rules"
    with pytest.raises(FileNotFoundError):
        NERTagger.load({"backend": "model", "model_dir": str(tmp_path / "missing"), "fallback_to_rules": False})


def test_unknown_backend():
    with pytest.raises(ValueError):
        NERTagger.load({"backend": "spacy"})


@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture missing")
def test_rules_quality_on_fixture():
    metrics = run_eval_ner({"backend": "rules"}, backend="rules", data_path=str(FIXTURE), write=False)
    # The fixture was written together with the rules -> optimistic; real gold will be lower.
    assert metrics["f1"] >= 0.8
    assert set(metrics["per_type"]) == {"SERVICE", "DEVICE", "TIME_PERIOD", "LOCATION", "AMOUNT",
                                        "NETWORK_TECH", "PLAN"}
    assert metrics["latency"]["p95_ms"] < 50
