import json

import pandas as pd

from triage.labeling.gold import (
    assign_annotators,
    cell_to_entities,
    inter_annotator_agreement,
    make_annotation_batches,
    read_annotations,
    resolve_gold,
)
from triage.labeling.llm_label import LabelCache, build_silver, label_records
from triage.labeling.parse import entities_to_spans, extract_json, validate_label
from triage.labeling.prompt import build_messages, json_schema, system_prompt
from triage.utils import load_config

TAX = load_config("taxonomy")


# ---------------------------------------------------------------- parse
def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure!\n```json\n{"a": {"b": "}"}}\n```') == {"a": {"b": "}"}}
    assert extract_json("no json here") is None
    assert extract_json('{"a": 1,}') is None


def test_validate_label_ok_and_normalised():
    lab, err = validate_label({"intent": "Mobile Data", "sub_intent": "slow-speed", "sentiment": "Negative",
                               "urgency": "medium", "entities": [{"text": "5G", "label": "network_tech"},
                                                                 {"text": "x", "label": "WRONG"}]}, TAX)
    assert err == []
    assert lab["intent"] == "mobile_data" and lab["sub_intent"] == "slow_speed"
    assert lab["entities"] == [{"text": "5G", "label": "NETWORK_TECH"}]


def test_validate_label_errors():
    lab, err = validate_label({"intent": "billing", "sub_intent": "slow_speed", "sentiment": "angry",
                               "urgency": "low", "entities": []}, TAX)
    assert lab is None and len(err) == 2
    assert validate_label(None, TAX)[1]


def test_entities_to_spans_rules():
    text = "My iPhone 12 has no data since Monday, and my iphone 12 also drops calls in Chicago."
    ents = [
        {"text": "my iPhone 12", "label": "DEVICE"},       # possessive trimmed
        {"text": "iPhone 12", "label": "DEVICE"},          # second occurrence (case-insensitive)
        {"text": "since Monday", "label": "TIME_PERIOD"},  # preposition trimmed
        {"text": "data", "label": "SERVICE"},
        {"text": "Paris", "label": "LOCATION"},            # not in text -> dropped
        {"text": "Chicago.", "label": "LOCATION"},         # edge punctuation trimmed
    ]
    spans, dropped = entities_to_spans(text, ents)
    for s in spans:
        assert text[s["start"]:s["end"]] == s["text"]
    got = [(s["label"], s["text"]) for s in spans]
    assert got == [("DEVICE", "iPhone 12"), ("SERVICE", "data"), ("TIME_PERIOD", "Monday"),
                   ("DEVICE", "iphone 12"), ("LOCATION", "Chicago")]
    assert [d["text"] for d in dropped] == ["Paris"]
    spans, _ = entities_to_spans("no signal for the past two days", [{"text": "the past two days", "label": "TIME_PERIOD"}])
    assert spans[0]["text"] == "the past two days"


def test_entities_word_boundary_and_overlap():
    spans, dropped = entities_to_spans("my data plan of 10GB data plan", [
        {"text": "data", "label": "SERVICE"}, {"text": "10GB data plan", "label": "PLAN"},
        {"text": "10GB", "label": "AMOUNT"}])
    assert [(s["label"], s["text"]) for s in spans] == [("SERVICE", "data"), ("PLAN", "10GB data plan")]
    assert any(d.get("reason") == "overlap" for d in dropped)
    spans, _ = entities_to_spans("metadata is fine", [{"text": "data", "label": "SERVICE"}])
    assert spans == []


# ---------------------------------------------------------------- prompt
def test_prompt_contains_taxonomy_and_schema():
    sp = system_prompt(TAX)
    for intent, subs in TAX["intents"].items():
        assert intent in sp
        for s in subs:
            assert s in sp
    msgs = build_messages("my internet is slow", [{"speaker": "agent", "text": "hi"}], TAX)
    assert msgs[0]["role"] == "system" and msgs[-1]["role"] == "user"
    assert "[agent] hi" in msgs[-1]["content"]
    schema = json_schema(TAX)
    assert set(schema["properties"]["intent"]["enum"]) == set(TAX["intents"])


# ---------------------------------------------------------------- labeling loop with a fake backend
class FakeBackend:
    name = "fake"

    def __init__(self):
        self.calls = 0

    def generate(self, batch):
        self.calls += 1
        out = []
        for msgs in batch:
            if msgs[-1]["content"].startswith("Your answer is invalid"):
                out.append(json.dumps({"intent": "mobile_data", "sub_intent": "slow_speed", "sentiment": "negative",
                                       "urgency": "medium", "entities": [{"text": "internet", "label": "SERVICE"}]}))
            elif "BROKEN" in msgs[-1]["content"]:
                out.append("I think it is mobile data")  # invalid -> retry
            else:
                out.append('{"intent": "other", "sub_intent": "thanks", "sentiment": "positive", "urgency": "low", '
                           '"entities": []}')
        return out


def test_label_records_retry_and_resume(tmp_path):
    recs = [
        {"id": "c1_1", "conversation_id": "c1", "turn_idx": 1, "context": [], "text": "thanks!", "pool": "silver"},
        {"id": "c2_1", "conversation_id": "c2", "turn_idx": 1, "context": [], "text": "BROKEN internet",
         "pool": "gold"},
    ]
    cache = LabelCache(tmp_path / "cache.jsonl")
    be = FakeBackend()
    label_records(recs, be, cache, TAX, {"batch_size": 2, "max_retries": 2})
    assert cache.items["c2_1"]["attempts"] == 2 and cache.items["c2_1"]["valid"]
    # resume: a new cache object reads the file, nothing left to label
    cache2 = LabelCache(tmp_path / "cache.jsonl")
    be2 = FakeBackend()
    label_records(recs, be2, cache2, TAX, {"batch_size": 2})
    assert be2.calls == 0
    rows, stats = build_silver(recs, cache2)
    assert stats["labelled"] == 2
    ent = rows[1]["entities"][0]
    assert rows[1]["text"][ent["start"]:ent["end"]] == "internet"
    assert rows[0]["label_source"] == "llm"
    # another prompt version ignores the cached answers
    assert len(LabelCache(tmp_path / "cache.jsonl", prompt_version="v999").items) == 0


# ---------------------------------------------------------------- gold sheets
def _gold_rows(n=40):
    return [{"id": f"g{i}_1", "conversation_id": f"g{i}", "turn_idx": 1, "text": f"my iPhone 12 has no data {i}",
             "context": [{"speaker": "agent", "text": "hello"}], "intent": "mobile_data", "sub_intent": "no_internet",
             "sentiment": "negative", "urgency": "high",
             "entities": [{"start": 3, "end": 12, "label": "DEVICE", "text": "iPhone 12"}]} for i in range(n)]


def test_assign_annotators_counts():
    a = assign_annotators([f"x{i}" for i in range(600)], 5, 15, seed=42)
    df = pd.DataFrame(a, columns=["id", "annotator", "pair"])
    assert df["id"].nunique() == 600
    assert (df[df["pair"] != ""]["id"].nunique()) == 150
    assert df.groupby("annotator").size().tolist() == [150] * 5


def test_export_import_kappa(tmp_path):
    rows = _gold_rows(40)
    paths = make_annotation_batches(rows, tmp_path, n_annotators=5, overlap_per_pair=2, seed=42, blind_overlap=False)
    # annotator 2 changes urgency on every row -> disagreement on overlap rows with annotator 2
    df2 = pd.read_csv(paths[1], encoding="utf-8-sig", dtype=str).fillna("")
    df2["urgency"] = "critical"
    df2.to_csv(paths[1], index=False, encoding="utf-8-sig")
    ann, errors = read_annotations(paths, TAX)
    assert errors == []
    iaa = inter_annotator_agreement(ann, TAX)
    assert iaa["n_overlap_items"] == 20
    assert iaa["raw_agreement"]["intent"] == 1.0
    assert iaa["raw_agreement"]["urgency"] < 1.0
    resolved = resolve_gold(ann)
    assert len(resolved) == 40 and resolved["needs_adjudication"].sum() > 0


def test_cell_to_entities():
    ents, err = cell_to_entities("DEVICE: iPhone 12 | time_period: since Monday | FOO: x | bad", {"DEVICE", "TIME_PERIOD"})
    assert ents == [{"label": "DEVICE", "text": "iPhone 12"}, {"label": "TIME_PERIOD", "text": "since Monday"}]
    assert len(err) == 2


def test_blind_overlap_hides_llm_columns(tmp_path):
    paths = make_annotation_batches(_gold_rows(40), tmp_path, n_annotators=5, overlap_per_pair=2, seed=42)
    df = pd.concat(pd.read_csv(p, encoding="utf-8-sig", dtype=str).fillna("") for p in paths)
    blind, own = df[df["pair"] != ""], df[df["pair"] == ""]
    hidden = ["intent", "sub_intent", "sentiment", "urgency", "entities",
              "llm_intent", "llm_sub_intent", "llm_sentiment", "llm_urgency", "llm_entities"]
    assert len(blind) > 0 and (blind[hidden] == "").all().all()
    assert (own["llm_intent"] != "").all() and (own["intent"] == own["llm_intent"]).all()


def test_build_silver_drops_placeholder_entities(tmp_path):
    rec = {"id": "c1_1", "conversation_id": "c1", "turn_idx": 1, "context": [], "text": "my <ID> on iPhone 12",
           "pool": "silver"}
    cache = LabelCache(tmp_path / "cache.jsonl")
    cache.add({"id": "c1_1", "valid": True, "model": "m", "label": {
        "intent": "account", "sub_intent": "access_pin", "sentiment": "neutral", "urgency": "low",
        "entities": [{"start": 3, "end": 7, "label": "SERVICE", "text": "<ID>"},
                     {"start": 11, "end": 20, "label": "DEVICE", "text": "iPhone 12"}]}})
    rows, stats = build_silver([rec], cache)
    assert [e["text"] for e in rows[0]["entities"]] == ["iPhone 12"]
    assert stats["placeholder_entities"] == 1


def test_merged_sub_intents_are_mapped():
    from triage.labeling.parse import merge_sub_intent
    assert merge_sub_intent("plan_change", "downgrade", TAX) == "switch_plan"
    assert merge_sub_intent("mobile_data", "slow_speed", TAX) == "slow_speed"
    lab, err = validate_label({"intent": "account", "sub_intent": "cancellation", "sentiment": "neutral",
                               "urgency": "low", "entities": []}, TAX)
    assert err == [] and lab["sub_intent"] == "account_management"
    for intent, merges in TAX["v1_merges"].items():
        assert not set(merges) & set(TAX["intents"][intent])          # old names are gone
        assert set(merges.values()) <= set(TAX["intents"][intent])     # targets exist
