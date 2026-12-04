from triage.classification.data import get_label
from triage.classification.features import MESSAGE_MARKER, build_input
from triage.schemas import Turn

CONTEXT = [
    {"speaker": "agent", "text": "Hello, how can I help?"},
    {"speaker": "client", "text": "hi"},
    {"speaker": "agent", "text": "Sure,   what is   the issue?"},
    {"speaker": "client", "text": "it's about data"},
]


def test_no_context_returns_plain_message():
    assert build_input("  my  internet\nis slow ", None, use_context=False) == "my internet is slow"
    assert build_input("my internet is slow", CONTEXT, use_context=False) == "my internet is slow"


def test_marker_present_even_without_context():
    assert build_input("slow data", None) == f"{MESSAGE_MARKER} slow data"
    assert build_input("slow data", []) == f"{MESSAGE_MARKER} slow data"


def test_context_order_and_speakers():
    out = build_input("my internet is slow", CONTEXT, max_context_turns=3)
    lines = out.split("\n")
    assert lines == [
        "client: hi",
        "agent: Sure, what is the issue?",
        "client: it's about data",
        f"{MESSAGE_MARKER} my internet is slow",
    ]


def test_max_context_turns_zero_and_empty_turns():
    assert build_input("x", CONTEXT, max_context_turns=0) == f"{MESSAGE_MARKER} x"
    ctx = [{"speaker": "agent", "text": "   "}, {"speaker": "AGENT", "text": "ok"}]
    assert build_input("x", ctx) == f"agent: ok\n{MESSAGE_MARKER} x"


def test_long_turn_is_cut_from_the_left():
    ctx = [{"speaker": "agent", "text": "a" * 500 + " what is the problem?"}]
    first_line = build_input("x", ctx, max_turn_chars=50).split("\n")[0]
    assert first_line.endswith("what is the problem?")
    assert len(first_line) == len("agent: ") + 50


def test_accepts_pydantic_turns():
    out = build_input("x", [Turn(speaker="agent", text="hi")])
    assert out == f"agent: hi\n{MESSAGE_MARKER} x"


def test_flat_sub_intent_label():
    rec = {"intent": "mobile_data", "sub_intent": "slow_speed"}
    assert get_label(rec, {"label_field": "sub_intent", "label_prefix_field": "intent"}) == "mobile_data/slow_speed"
    assert get_label(rec, {"label_field": "intent"}) == "mobile_data"
    assert get_label({"intent": ""}, {"label_field": "intent"}) is None
