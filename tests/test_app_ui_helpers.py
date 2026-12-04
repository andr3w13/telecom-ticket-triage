import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from ui_helpers import (  # noqa: E402
    PRESETS,
    explain_refusal,
    highlight_entities,
    load_kb_index,
    parse_history,
    render_draft_html,
)

from triage.api.validation import validate_text  # noqa: E402
from triage.schemas import Entity  # noqa: E402


def test_parse_history():
    raw = "agent: Hello, how can I help?\nCustomer: my internet\nis slow\n\nA: ok"
    assert parse_history(raw) == [
        {"speaker": "agent", "text": "Hello, how can I help?"},
        {"speaker": "client", "text": "my internet is slow"},
        {"speaker": "agent", "text": "ok"},
    ]
    assert parse_history("") == []


def test_highlight_entities_escapes_and_fixes_offsets():
    text = "slow <b>internet</b> on iphone 13"
    entities = [
        Entity(label="DEVICE", text="iphone 13", start=0, end=0),  # wrong offsets -> found by search
        Entity(label="SERVICE", text="internet", start=8, end=16),
    ]
    out = highlight_entities(text, entities)
    assert "&lt;b&gt;" in out and "<b>internet</b>" not in out.replace("<b>SERVICE</b>", "")
    assert "DEVICE" in out and "SERVICE" in out


def test_render_draft_html():
    out = render_draft_html("Restart <now> [KB-001].\n[UNVERIFIED] Bad.")
    assert "&lt;now&gt;" in out and "KB-001</span>" in out and "<br>" in out
    assert "не подтверждено" in out


def test_explain_refusal():
    assert "LLM" in explain_refusal("llm_unavailable: no GPU. Recommend escalation to L2 support.")
    assert explain_refusal(None)
    assert explain_refusal("weird") == "weird"


def test_presets_are_valid_input():
    for preset in PRESETS:
        validate_text(preset["text"])
        parse_history(preset["history"])


def test_load_kb_index_from_fixture():
    index = load_kb_index(["kb/does_not_exist.jsonl", "tests/fixtures/generation_kb_sample.jsonl"])
    assert "KB-001" in index
