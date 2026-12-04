"""KB file, KB validator and the dev eval set (P4)."""

from __future__ import annotations

import json
import os

import pytest

from triage.retrieval.kb import load_kb, load_kb_source, load_not_covered, load_taxonomy, run_build_kb, validate_kb
from triage.utils import ROOT, load_config

CFG = load_config("retrieval")
# The KB is labeled for taxonomy v1 (cfg kb_taxonomy_version). Until P1's v1 taxonomy is merged into
# configs/taxonomy.yaml, point TRIAGE_TAXONOMY_PATH at it to run the coverage tests locally.
TAX_PATH = os.environ.get("TRIAGE_TAXONOMY_PATH") or CFG["taxonomy_path"]
TAX = load_taxonomy(TAX_PATH)
TAXONOMY = TAX["intents"]
needs_kb_taxonomy = pytest.mark.skipif(
    TAX["version"] != CFG["kb_taxonomy_version"],
    reason=f"{TAX_PATH} is taxonomy v{TAX['version']}, KB is labeled for v{CFG['kb_taxonomy_version']}",
)
KB_INTENTS = {a.intent for a in load_kb(CFG["kb_path"])}


def _article(**kw) -> dict:
    base = {
        "kb_id": "KB-001",
        "title": "Calls keep dropping",
        "intent": "call_quality",
        "sub_intents": ["dropped_calls"],
        "symptoms": ["Calls disconnect in the middle", "Frequent dropped calls"],
        "steps": ["Restart the phone and test again.", "Install the latest software update.", "Reset network settings."],
        "preconditions": "Calls connect but then drop.",
        "escalation": "Escalate to Network Engineering after all steps.",
        "basis": "general",
    }
    base.update(kw)
    return base


def test_kb_file_loads_and_matches_contract():
    articles = load_kb("kb/kb.jsonl")
    assert 80 <= len(articles) <= 120
    ids = [a.kb_id for a in articles]
    assert len(ids) == len(set(ids))
    assert all(a.source == "synthetic" for a in articles)
    assert ids == sorted(ids)


@needs_kb_taxonomy
def test_kb_source_is_valid_and_covers_taxonomy():
    report = validate_kb(load_kb_source("kb/source"), TAXONOMY)
    assert report["errors"] == []
    for key, ids in report["coverage"].items():
        assert ids, f"no article for {key}"
    # every sub-intent except other/* is in the coverage table
    expected = sum(len(v) for k, v in TAXONOMY.items() if k != "other")
    assert len(report["coverage"]) == expected


def test_kb_jsonl_is_in_sync_with_source():
    """kb.jsonl must be rebuilt (build-kb) after editing kb/source/*.yaml."""
    built = {a.kb_id: a for a in validate_kb(load_kb_source("kb/source"), TAXONOMY)["articles"]}
    on_disk = {a.kb_id: a for a in load_kb("kb/kb.jsonl")}
    assert built == on_disk


def test_not_covered_topics_have_examples():
    topics = load_not_covered("kb/source")
    assert len(topics) >= 10
    for t in topics:
        assert t["topic"] and t["examples"]


@pytest.mark.parametrize(
    "records, needle",
    [
        ([_article(), _article()], "duplicate kb_id"),
        ([_article(kb_id="KB-1")], "kb_id must look like"),
        ([_article(sub_intents=["no_signal"])], "not in taxonomy"),
        ([_article(intent="other", sub_intents=["greeting"])], "not a taxonomy intent"),
        ([_article(steps=["Visit https://example.com for details please."] * 3)], "URL"),
        ([_article(escalation="Call 1-800-123-4567 to reach the escalation team.")], "phone"),
        ([_article(steps=["See KB-099 for the full procedure here.", "Restart the phone now.", "Reset network settings."])], "missing article"),
        ([_article(symptoms=["only one symptom here"])], "symptoms"),
        ([_article(extra_field="x")], "unknown keys"),
    ],
)
def test_validator_catches_errors(records, needle):
    report = validate_kb(records, TAXONOMY)
    assert any(needle in e for e in report["errors"]), report["errors"]


def test_validator_reports_missing_coverage():
    report = validate_kb([_article()], TAXONOMY)
    assert any("coverage: no article for network_coverage/no_signal" in e for e in report["errors"])


@needs_kb_taxonomy
def test_build_kb_check_only_runs_on_committed_file(capsys):
    report = run_build_kb(check_only=True, taxonomy_path=TAX_PATH)
    assert report["errors"] == []
    assert report["written"] == []
    assert report["taxonomy_version"] == CFG["kb_taxonomy_version"]


def test_build_kb_reports_taxonomy_version_mismatch(tmp_path, capsys):
    old = tmp_path / "taxonomy_v0.yaml"
    old.write_text("intents:\n  call_quality: [dropped_calls]\n  other: [greeting]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        run_build_kb(check_only=True, taxonomy_path=old)
    assert "labeled for v1" in capsys.readouterr().out


def test_dev_set_is_consistent_with_kb():
    kb_ids = {a.kb_id for a in load_kb("kb/kb.jsonl")}
    rows = [json.loads(line) for line in (ROOT / "data/eval/retrieval_dev.jsonl").open(encoding="utf-8")]
    assert len(rows) >= 150
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["query"].strip()
        assert r["answerable"] == bool(r["relevant_kb_ids"])
        assert set(r["relevant_kb_ids"]) <= kb_ids, r["id"]
        assert r["intent"] in KB_INTENTS | {"other"}, r["id"]
        if r["intent"] in TAXONOMY and TAX["version"] == CFG["kb_taxonomy_version"]:
            assert r["sub_intent"] in TAXONOMY[r["intent"]], r["id"]
        assert r["source"] in {"corpus", "paraphrase", "paraphrase_context"}
    assert sum(r["source"] == "corpus" for r in rows) >= 100
    assert sum(not r["answerable"] for r in rows) >= 20
