"""End-to-end checks of the data_dir code paths used in Colab (no torch needed)."""

import json
from pathlib import Path

import pytest

from triage.attributes.train import train_tfidf_baselines
from triage.ner.bio import IGNORE_INDEX, build_label_list
from triage.ner.data import read_jsonl
from triage.ner.train import encode_examples, run_eval_ner

FIXTURE = Path(__file__).parent / "fixtures" / "ner_attributes_sample.jsonl"
REQUIRED = {"task", "model", "config", "seed", "git_commit", "split", "metrics"}


@pytest.fixture()
def data_dir(tmp_path):
    rows = read_jsonl(FIXTURE)
    d = tmp_path / "processed"
    d.mkdir()
    for split in ("train", "val", "test"):
        with (d / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                if r["split"] == split:
                    f.write(json.dumps(r) + "\n")
    return d


def test_run_eval_ner_writes_metrics(data_dir, tmp_path):
    out_dir = tmp_path / "metrics"
    cfg = {"backend": "rules", "data_dir": str(data_dir), "metrics_dir": str(out_dir)}
    res = run_eval_ner(cfg, backend="rules")
    payload = json.loads((out_dir / "ner_rules.json").read_text(encoding="utf-8"))
    assert REQUIRED <= set(payload)
    assert payload["split"] == "test" and "val_metrics" in payload
    assert {"precision", "recall", "f1", "per_type"} <= set(payload["metrics"])
    assert res["f1"] == payload["metrics"]["f1"]


def test_tfidf_baselines_write_models_and_metrics(data_dir, tmp_path):
    cfg = {"baseline": {"data_dir": str(data_dir), "model_root": str(tmp_path / "models"),
                        "metrics_dir": str(tmp_path / "metrics"), "seed": 42,
                        "urgency": {"use_context": True}},
           "urgency_rules": {"enabled": True, "mode": "raise"}}
    train_tfidf_baselines(cfg)
    for task in ("sentiment", "urgency"):
        assert (tmp_path / "models" / f"{task}_tfidf_logreg" / "model.joblib").exists()
        payload = json.loads((tmp_path / "metrics" / f"{task}_tfidf_logreg.json").read_text(encoding="utf-8"))
        assert REQUIRED <= set(payload) and "macro_f1" in payload["metrics"]
    urg = json.loads((tmp_path / "metrics" / "urgency_tfidf_logreg.json").read_text(encoding="utf-8"))
    assert "rules_ablation" in urg["metrics"]


class _FakeEncoding(dict):
    def __init__(self, ids, word_ids):
        super().__init__(input_ids=ids, attention_mask=[1] * len(ids))
        self._word_ids = word_ids

    def word_ids(self):
        return self._word_ids


class _FakeTokenizer:
    """Splits every word longer than 4 chars into two subwords; adds CLS/SEP."""

    def __call__(self, words, is_split_into_words, truncation, max_length):
        word_ids = [None]
        for i, w in enumerate(words):
            word_ids += [i, i] if len(w) > 4 else [i]
        word_ids = word_ids[: max_length - 1] + [None]
        return _FakeEncoding(list(range(len(word_ids))), word_ids)


def test_encode_examples_alignment():
    labels = build_label_list(["SERVICE", "DEVICE"])
    label2id = {l: i for i, l in enumerate(labels)}
    ex = {"text": "my internet on iphone", "entities": [
        {"start": 3, "end": 11, "label": "SERVICE"}, {"start": 15, "end": 21, "label": "DEVICE"}]}
    feat = encode_examples([ex], _FakeTokenizer(), label2id, max_length=64)[0]
    # tokens: CLS my inter##net on iph##one SEP
    assert feat["labels"] == [IGNORE_INDEX, label2id["O"], label2id["B-SERVICE"], IGNORE_INDEX,
                              label2id["O"], label2id["B-DEVICE"], IGNORE_INDEX, IGNORE_INDEX]
