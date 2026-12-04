from pathlib import Path

import pytest

from triage.ner.bio import (IGNORE_INDEX, align_labels_with_tokens, bio_to_spans, build_label_list,
                            first_subword_predictions, spans_to_bio, tokenize_words)
from triage.ner.data import read_jsonl
from triage.ner.metrics import evaluate_spans

FIXTURE = Path(__file__).parent / "fixtures" / "ner_attributes_sample.jsonl"


def test_tokenize_punctuation_and_numbers():
    words = [w.text for w in tokenize_words("I paid $45.99, on wi-fi (iphone's 3G/4G)!")]
    assert words == ["I", "paid", "$", "45.99", ",", "on", "wi-fi", "(", "iphone", "'", "s",
                     "3G", "/", "4G", ")", "!"]


def test_offsets_match_text():
    text = "my  internet\tsince monday..."
    for w in tokenize_words(text):
        assert text[w.start:w.end] == w.text


def test_spans_to_bio_basic():
    text = "slow internet on my iPhone 13 since monday."
    spans = [{"start": 5, "end": 13, "label": "SERVICE"},
             {"start": 20, "end": 29, "label": "DEVICE"},
             {"start": 36, "end": 42, "label": "TIME_PERIOD"}]
    words, tags = spans_to_bio(text, spans)
    assert [w.text for w in words] == ["slow", "internet", "on", "my", "iPhone", "13", "since", "monday", "."]
    assert tags == ["O", "B-SERVICE", "O", "O", "B-DEVICE", "I-DEVICE", "O", "B-TIME_PERIOD", "O"]


def test_partial_word_span_expands_to_word():
    text = "my iphone's screen"
    words, tags = spans_to_bio(text, [{"start": 3, "end": 7, "label": "DEVICE"}])  # "ipho"
    assert tags[1] == "B-DEVICE"
    assert bio_to_spans(text, words, tags)[0]["text"] == "iphone"


def test_overlapping_spans_keep_first_longest():
    text = "unlimited data plan"
    spans = [{"start": 10, "end": 14, "label": "SERVICE"}, {"start": 0, "end": 19, "label": "PLAN"}]
    _, tags = spans_to_bio(text, spans)
    assert tags == ["B-PLAN", "I-PLAN", "I-PLAN"]


def test_bio_to_spans_lenient_orphan_i():
    text = "on 5G now"
    words = tokenize_words(text)
    spans = bio_to_spans(text, words, ["O", "I-NETWORK_TECH", "O"])
    assert spans == [{"start": 3, "end": 5, "label": "NETWORK_TECH", "text": "5G"}]


@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture missing")
def test_fixture_roundtrip_is_lossless():
    """Gold spans in the fixture are word-aligned, so span -> BIO -> span is identity."""
    for ex in read_jsonl(FIXTURE):
        words, tags = spans_to_bio(ex["text"], ex["entities"])
        back = bio_to_spans(ex["text"], words, tags)
        assert [(s["start"], s["end"], s["label"]) for s in back] == \
               [(e["start"], e["end"], e["label"]) for e in ex["entities"]], ex["text"]
        for e in ex["entities"]:
            assert ex["text"][e["start"]:e["end"]] == e["text"]


def test_label_list_and_alignment():
    labels = build_label_list(["DEVICE"])
    assert labels == ["O", "B-DEVICE", "I-DEVICE"]
    # [CLS] my iph ##one 13 [SEP]  -> words: my(0) iphone(1) 13(2)
    word_ids = [None, 0, 1, 1, 2, None]
    word_labels = [0, 1, 2]
    assert align_labels_with_tokens(word_ids, word_labels) == [IGNORE_INDEX, 0, 1, IGNORE_INDEX, 2, IGNORE_INDEX]
    assert align_labels_with_tokens(word_ids, word_labels, label_all_subwords=True)[3] == 1
    assert first_subword_predictions(word_ids, [9, 0, 1, 7, 2, 9], n_words=4) == [0, 1, 2, None]


def test_strict_eval_penalizes_boundary_errors():
    text = "my iphone 13 is slow"
    gold = [[{"start": 3, "end": 12, "label": "DEVICE"}]]
    assert evaluate_spans([text], gold, gold)["f1"] == 1.0
    partial = [[{"start": 3, "end": 9, "label": "DEVICE"}]]  # "iphone" without "13"
    res = evaluate_spans([text], gold, partial)
    assert res["f1"] == 0.0
    assert res["per_type"]["DEVICE"]["support"] == 1
