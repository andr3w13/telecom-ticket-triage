import json
from pathlib import Path

import pytest

from triage.attributes import AttributesPredictor
from triage.attributes.baseline import TfidfAttributeModel, format_input
from triage.attributes.rules import UrgencyRules, money_amounts
from triage.attributes.train import (classification_metrics, run_attributes_ablation,
                                     train_tfidf_baselines, urgency_ablation)
from triage.ner.data import read_jsonl, write_metrics

FIXTURE = Path(__file__).parent / "fixtures" / "ner_attributes_sample.jsonl"
RULES_ONLY = {"sentiment": {"backend": "rules"}, "urgency": {"backend": "rules"}}


@pytest.fixture(scope="module")
def rules():
    return UrgencyRules.from_yaml()


@pytest.fixture(scope="module")
def examples():
    return read_jsonl(FIXTURE)


@pytest.mark.parametrize("text, signal", [
    ("my phone was stolen yesterday", "theft_or_loss"),
    ("I lost my phone at the mall", "theft_or_loss"),
    ("there are unauthorized charges, this is fraud", "fraud"),
    ("I never authorized this purchase", "fraud"),
    ("I have no service at all since morning", "total_outage"),
    ("this is an emergency, I need to call 911", "emergency"),
    ("this is the third time I'm contacting you", "repeat_contact"),
    ("I was charged $250 on my bill", "large_amount"),
])
def test_signals_fire(rules, text, signal):
    assert signal in [h.name for h in rules.detect(text)]


def test_signals_do_not_fire_on_normal_text(rules):
    assert rules.detect("how do I set up voicemail on my phone?") == []
    assert rules.detect("my bill is $25 this month, why?") == []  # below threshold


def test_raise_mode_never_lowers(rules):
    assert rules.apply("phone stolen!", "low")[0] == "critical"
    assert rules.apply("how do I check my balance", "high")[0] == "high"
    assert rules.apply("urgent please, slow data", "critical")[0] == "critical"


def test_repeat_contact_depends_on_sentiment(rules):
    text = "I already called and the internet is still not working"
    assert rules.apply(text, "medium", sentiment="neutral")[0] == "high"
    assert rules.apply(text, "medium", sentiment="negative")[0] == "critical"


def test_money_amounts():
    assert money_amounts("charged $1,200.50 and 30 dollars") == [1200.5, 30.0]


def test_predictor_rules_contract():
    p = AttributesPredictor.load(RULES_ONLY)
    out = p.predict("my phone was stolen, block my sim right away!", context=None)
    assert set(out) >= {"sentiment", "urgency"}
    for head in ("sentiment", "urgency"):
        assert set(out[head]) == {"label", "confidence"}
        assert 0.0 <= out[head]["confidence"] <= 1.0
    assert out["urgency"]["label"] == "critical"
    assert "theft_or_loss" in out["urgency_signals"]
    assert p.predict("thank you, that fixed it!")["sentiment"]["label"] == "positive"


def test_predictor_falls_back_without_model(tmp_path):
    cfg = {"sentiment": {"backend": "tfidf", "model_dir": str(tmp_path / "none")},
           "urgency": {"backend": "transformer", "model_dir": str(tmp_path / "none")}}
    p = AttributesPredictor.load(cfg)
    assert p.backends == {"sentiment": "rules", "urgency": "rules"}
    with pytest.raises(FileNotFoundError):
        AttributesPredictor.load(dict(cfg, fallback_to_rules=False))


def test_format_input_context():
    ctx = [{"speaker": "agent", "text": "hi"}, {"speaker": "client", "text": "no data"}]
    assert format_input("still broken", ctx, use_context=True, max_context_turns=1) == "client: no data [SEP] still broken"
    assert format_input("still broken", ctx, use_context=False) == "still broken"


def test_tfidf_train_save_load_and_rules(tmp_path, examples):
    train = [ex for ex in examples if ex["split"] == "train"]
    model = TfidfAttributeModel("urgency", {"use_context": True}).fit(train)
    model.save(tmp_path / "urg")
    loaded = TfidfAttributeModel.load(tmp_path / "urg")
    out = loaded.predict("my phone was stolen", [])
    assert out["label"] in {"low", "medium", "high", "critical"}

    cfg = {"sentiment": {"backend": "rules"},
           "urgency": {"backend": "tfidf", "model_dir": str(tmp_path / "urg")},
           "urgency_rules": {"enabled": True, "mode": "raise", "confidence": 0.9}}
    p = AttributesPredictor.load(cfg)
    assert p.backends["urgency"] == "tfidf"
    assert p.predict("someone stole my phone")["urgency"]["label"] == "critical"
    off = AttributesPredictor.load(dict(cfg, urgency_rules={"enabled": False}))
    assert off.urgency_rules is None


def test_train_tfidf_baselines_on_fixture(examples):
    res = train_tfidf_baselines(data_path=str(FIXTURE), write=False)
    for task in ("sentiment", "urgency"):
        for split in ("val", "test"):
            assert 0.0 <= res[task][split]["macro_f1"] <= 1.0
    abl = res["urgency"]["test"]["rules_ablation"]
    assert {"without_rules", "with_rules", "delta_macro_f1", "n_changed"} <= set(abl)


def test_urgency_ablation_counts(rules):
    exs = [{"text": "my phone was stolen", "urgency": "critical"},
           {"text": "how do I pay my bill", "urgency": "low"}]
    res = urgency_ablation(exs, ["medium", "low"], ["negative", "neutral"], rules)
    assert res["n_changed"] == 1 and res["n_fixed"] == 1 and res["n_broken"] == 0
    assert res["delta_macro_f1"] > 0


def test_run_ablation_on_fixture():
    res = run_attributes_ablation(split="test", data_path=str(FIXTURE), write=False,
                                  cfg_overrides=RULES_ONLY)
    assert "with_rules" in res


def test_classification_metrics_and_writer(tmp_path):
    m = classification_metrics(["low", "high"], ["low", "low"], ["low", "medium", "high", "critical"])
    assert m["per_class"]["high"]["recall"] == 0.0
    path = write_metrics(tmp_path / "x.json", "urgency", "test", {"a": 1}, "test", m)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert {"task", "model", "config", "seed", "git_commit", "split", "metrics"} <= set(payload)
