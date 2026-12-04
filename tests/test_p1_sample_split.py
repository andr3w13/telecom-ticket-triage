import pandas as pd
import pytest

from triage.data.io import order_turns
from triage.data.sample import allocate, candidate_table, select_sample
from triage.data.split import check_no_leakage, make_splits

TOPICS = [
    "My internet speed is really slow lately, can you check it?",
    "I need to activate roaming before my trip to Spain next week.",
    "My bill is higher than usual and I don't understand the extra charge.",
    "My screen is cracked and I need a repair under warranty.",
    "My phone was stolen yesterday, please block my SIM card.",
]


def _turns(n_conv: int = 300) -> pd.DataFrame:
    rows = []
    for i in range(n_conv):
        cid = f"c{i:04d}"
        texts = [
            ("agent", "Thank you for calling Union Mobile, how can I help?"),
            ("client", TOPICS[i % len(TOPICS)]),
            ("agent", "Can you verify your PIN?"),
            ("client", "Sure, my account PIN is 1234."),
            ("agent", "Thanks. What device do you use?"),
            ("client", "I'm using an iPhone 12 and it has been like this for three days."),
            ("agent", "Anything else?"),
            ("client", "No, that's all for now. Thanks again!"),
        ]
        for j, (sp, t) in enumerate(texts):
            rows.append({"conversation_id": cid, "speaker": sp, "date_time": f"2023-09-01T10:{j:02d}:00+00:00",
                         "text": t, "row_idx": len(rows)})
    return order_turns(pd.DataFrame(rows))


def test_order_turns_adds_index():
    t = _turns(3)
    assert t.groupby("conversation_id")["turn_idx"].max().tolist() == [7, 7, 7]


def test_candidate_table_filters_and_prelabels():
    cand = candidate_table(_turns(10))
    assert set(cand["category"]) <= {"informative", "courtesy"}
    assert not cand["text"].str.contains("1234").any()  # identification turn removed / PII masked
    # the follow-up turn without keywords inherits the conversation topic
    follow = cand[cand["text"].str.startswith("I'm using an iPhone")]
    assert (follow["pre_label_source"] == "conversation").all()


def test_allocate_respects_floor_total_and_availability():
    q = allocate({"a": 0.9, "b": 0.08, "c": 0.02}, total=100, floor=10, available={"a": 1000, "b": 1000, "c": 5})
    assert q["c"] == 5 and q["b"] >= 10
    assert sum(q.values()) == 100


def test_select_sample_no_gold_silver_overlap():
    cand = candidate_table(_turns(300))
    cfg = {"sample": {"n_messages": 200, "gold_candidates": 50, "n_conversations": 120, "gold_min_per_topic": 5,
                      "min_per_topic": 10, "max_turns_per_conversation": 3, "other_share": 0.06}}
    s = select_sample(cand, cfg, seed=42)
    gold = set(s[s["pool"] == "gold"]["conversation_id"])
    silver = set(s[s["pool"] == "silver"]["conversation_id"])
    assert not gold & silver
    assert s[s["pool"] == "gold"].groupby("conversation_id").size().max() == 1
    assert s[s["pool"] == "silver"].groupby("conversation_id").size().max() <= 3
    assert (s["pool"] == "gold").sum() == 50
    # deterministic with the same seed
    s2 = select_sample(cand, cfg, seed=42)
    assert s["conversation_id"].tolist() == s2["conversation_id"].tolist()


def _rows(n_conv: int, pool: str, prefix: str) -> list[dict]:
    intents = ["billing", "roaming", "mobile_data"]
    return [
        {"id": f"{prefix}{i}_{j}", "conversation_id": f"{prefix}{i}", "turn_idx": j, "text": "x",
         "intent": intents[i % 3], "pool": pool}
        for i in range(n_conv) for j in range(2)
    ]


def test_make_splits_no_leakage_and_gold_pool_excluded():
    silver = _rows(100, "silver", "s") + _rows(20, "gold", "g")
    gold = [{**r, "label_source": "human"} for r in _rows(20, "gold", "g")]
    sp = make_splits(silver, gold, val_size=0.15, seed=42)
    assert len(sp["test"]) == 40
    assert not {r["conversation_id"] for r in sp["train"] + sp["val"]} & {r["conversation_id"] for r in sp["test"]}
    assert len(sp["train"]) + len(sp["val"]) == 200
    assert 0.08 < len(sp["val"]) / 200 < 0.25
    assert {r["split"] for r in sp["val"]} == {"val"}


def test_check_no_leakage_raises():
    with pytest.raises(ValueError):
        check_no_leakage(a=[{"conversation_id": "x"}], b=[{"conversation_id": "x"}])
