"""Mine candidate client turns from the raw corpus for manual retrieval-eval labeling.

This is how the ``source: corpus`` part of ``data/eval/retrieval_dev.jsonl`` was built:
keyword patterns per sub-intent select client turns, PII is masked, and a human (P4)
read every candidate and assigned ``relevant_kb_ids`` by hand (candidates that matched a
keyword but were about something else were dropped or relabeled).

Usage (CPU, ~20 s for 600k rows)::

    PYTHONPATH=src python -m triage.retrieval.eval_candidates --nrows 600000 --per-pattern 8 \
        --out data/interim/retrieval_candidates.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import warnings
from pathlib import Path
from typing import Any

from triage.retrieval.kb import resolve_path

RAW_CSV = "data/raw/telecom_200k.csv"

# sub_intent -> regex over the lowercased client turn. Deliberately broad: precision comes
# from the manual review, not from the pattern.
PATTERNS: dict[str, str] = {
    "no_signal": r"no (signal|service|bars)|lost (my )?signal|can't get (any )?signal",
    "weak_signal_area": r"poor (reception|coverage|signal)|weak signal|signal (strength|reception)|\b5g\b",
    "outage": r"(network|service) outage|outage in (my|the) area",
    "dropped_calls": r"dropp?(ed|ing) calls?|calls? (keep )?drop",
    "poor_audio": r"static|echo|robotic|choppy|can't hear|cannot hear|call quality",
    "cannot_call": r"(can't|cannot|unable to) (make|receive) (any )?calls|straight to voicemail|international call",
    "no_internet": r"(no|can't|cannot|unable to)( access( the)?)? (internet|data)|data (is not|isn't|not) working|data connectivity",
    "slow_speed": r"slow (data|internet|speeds?)|(data|internet|speeds?) (is|are|has been) (really |very )?slow|throttl",
    "apn_settings": r"\bapn\b|access point",
    "data_limit": r"data (limit|cap|usage)|run(ning)? out of data|ran out of data|data boost|more data|data pack",
    "sms_not_sent": r"(can't|cannot|unable to) send (text|messages|sms)|texts? (are|is) not (sending|going through|delivered)",
    "sms_not_received": r"(not|n't) (receiving|getting) (any )?(texts?|messages|sms)|verification code",
    "mms": r"\bmms\b|picture messag|group (text|messag)",
    "unexpected_charge": r"(unexpected|unknown|extra|strange|suspicious|unauthori[sz]ed|incorrect) charges?|overcharg|charged (for|twice|extra)",
    "bill_explanation": r"(understand|explain|confus\w*) (about )?(my )?bill|bill (is|was) (higher|more)|prorat",
    "refund": r"refund",
    "payment_failed": r"payment (failed|declined|didn't go through|did not go through)|declined|(can't|unable to) (make a )?pay",
    "autopay": r"auto ?pay|automatic payment",
    "top_up": r"top.?up|prepaid (balance|account)|recharge|refill",
    "upgrade": r"upgrad",
    "downgrade": r"downgrad|cheaper plan|lower (my )?(plan|bill)|smaller plan",
    "add_on": r"add(ing)? (a |an )?(new )?(line|add-on|feature)|family plan",
    "plan_info": r"(what|which) plans?|plan (options|details)|rollover|discount|promotion",
    "activate_roaming": r"travel|trip|abroad|international roaming",
    "roaming_not_working": r"(abroad|overseas|roaming).{0,40}(not working|doesn't work|no service|can't)",
    "roaming_charges": r"roaming (charges|fees|rates|costs?)|international (charges|rates)",
    "activation": r"activat\w* (my |a |the )?(new )?(sim|line|phone|device)",
    "replacement": r"(new|replacement|replace|damaged) sim",
    "puk_locked": r"\bpuk\b|sim (is )?locked|sim pin",
    "esim_transfer": r"e-?sim",
    "personal_data": r"(change|update) (my )?(address|email|name)|personal (information|data)",
    "access_pin": r"forgot (my )?(pin|password)|reset (my )?(pin|password)|(can't|unable to) log ?in|locked out|two-factor",
    "ownership": r"(transfer|change) (the )?ownership|account holder|authorized user",
    "cancellation": r"cancel (my )?(service|account|plan|contract)|suspend (my )?(service|line)",
    "settings": r"software update|wi-?fi calling|call forwarding|call waiting|spam|block (a |this )?(number|calls)|unlock (my )?phone",
    "voicemail": r"voicemail|greeting",
    "hotspot": r"hotspot|tether",
    "new_device_setup": r"new phone|new device|transfer (my )?(contacts|data)|compatible",
    "port_in": r"(switch|transfer|bring|port)\w* (my number )?(to|over to) union|keep my (phone )?number",
    "port_out": r"port (my number )?out|switch(ing)? to (another|a different) (provider|carrier)",
    "block_sim": r"(lost|stolen).{0,30}(phone|device|sim)|block (my )?sim|sim swap",
    "device_blocking": r"track (my|its)|find my (phone|device)|locate|blacklist|imei",
    # Added for taxonomy v1. New patterns go at the END: the random sampling runs pattern by
    # pattern, so earlier candidates (and the indices used in build_dev_set.py) stay the same.
    "call_features": r"conference call|caller id|call waiting|call forwarding|wi-?fi calling",
    "battery": r"battery",
    "bluetooth": r"bluetooth",
    "purchase_upgrade": r"(buy|purchas\w*|order\w*) (a )?(new )?(phone|device)|financ",
    "accessories": r"accessor|charger|headphone|headset|phone case|power bank",
    "repair_warranty": r"repair|warranty|broken|cracked|charging port",
    "insurance_claim": r"insurance|protection plan|file a claim",
    "trade_in_return": r"trade.?in|recycl|return (my|the|a)\b",
    "streaming_tv": r"stream|netflix|\btv\b|gaming|\bgames?\b",
    "cloud_storage": r"cloud|backup",
    "iot_smart_home": r"smart home|\biot\b|sensor|connected (car|device)|tractor",
    "apps_issue": r"\bapps?\b|calendar|\bemail\b|\bgps\b|navigation",
    "mobile_payments": r"contactless|mobile wallet|google pay|apple pay|gift card",
    "security_services": r"\bvpn\b|antivirus|parental|content filter",
    "spam_scam": r"scam|phishing|suspicious (email|text|call|link)",
    "account_compromised": r"hack|unauthori[sz]ed|identity theft",
    "privacy_concern": r"privacy|personal (data|information)",
}

_GREETING_NAME = re.compile(
    r"\b(Hi|Hello|Hey|Thanks|Thank you|Bye|Goodbye|Okay|Sure|Yes|Great|Sorry|Good (?:morning|afternoon|evening))"
    r"(,?)\s+[A-Z][a-z]+(?=[,.!?]|\s+I\b)"
)
_TRAILING_NAME = re.compile(r",\s+[A-Z][a-z]+([.!?]?)\s*$")
_COMMA_NAME = re.compile(r",\s+[A-Z][a-z]+(?=[.!?,])")  # "Thank you, Alissa." -> "Thank you."
_MY_NAME = re.compile(r"\b(my name is|this is|I am)\s+[A-Z][a-z]+(\s+[A-Z][a-z]+)?", re.IGNORECASE)
_PIN = re.compile(r"\b(pin|password|passcode|pin code)(\s+number)?(\s+is|:)?\s*[\d*#X-]{3,}", re.IGNORECASE)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
_PHONE = re.compile(r"\+?\(?\d[\d\-\s().]{7,}\d")
_LONG_NUM = re.compile(r"\b\d{5,}\b")
_SHORT_PHONE = re.compile(r"\b\d{3}-\d{4}\b")
_SHORT_PIN = re.compile(r"\b(it's|is|are)\s+\d{4}\b", re.IGNORECASE)  # "...my PIN? It's 1234"


def mask_pii(text: str) -> str:
    """Mask PINs, phone/account numbers, e-mails and person names in greetings.

    Heuristic: always review the result by hand before committing it.
    """
    t = str(text)
    t = _EMAIL.sub("<EMAIL>", t)
    t = _PIN.sub(lambda m: f"{m.group(1)}{m.group(3) or ' is'} <PIN>", t)
    t = _PHONE.sub("<PHONE>", t)
    t = _LONG_NUM.sub("<NUM>", t)
    t = _SHORT_PHONE.sub("<PHONE>", t)
    t = _SHORT_PIN.sub(lambda m: f"{m.group(1)} <PIN>", t)
    t = _MY_NAME.sub(lambda m: f"{m.group(1)} <NAME>", t)
    t = _GREETING_NAME.sub(lambda m: m.group(1) + m.group(2), t)
    t = _TRAILING_NAME.sub(lambda m: m.group(1), t)
    t = _COMMA_NAME.sub("", t)
    return " ".join(t.split())


def mine_candidates(
    csv_path: str | Path = RAW_CSV, nrows: int = 600_000, per_pattern: int = 8, context_turns: int = 3, seed: int = 42
) -> list[dict[str, Any]]:
    """Return up to ``per_pattern`` masked client turns (with context) per sub-intent pattern."""
    import pandas as pd

    df = pd.read_csv(resolve_path(csv_path), nrows=nrows)
    df["text"] = df["text"].astype(str)
    df["turn_idx"] = df.groupby("conversation_id", sort=False).cumcount()
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    client = df[df["speaker"] == "client"]
    low = client["text"].str.lower()
    for sub, pattern in PATTERNS.items():
        with warnings.catch_warnings():  # "pattern has match groups" is harmless here
            warnings.simplefilter("ignore", UserWarning)
            rows = client[low.str.contains(pattern, regex=True)]
        rows = rows[rows["text"].str.split().str.len() >= 6]
        idx = list(rows.index)
        rng.shuffle(idx)
        for i in idx[:per_pattern]:
            row = df.loc[i]
            conv = df[(df["conversation_id"] == row["conversation_id"]) & (df["turn_idx"] < row["turn_idx"])]
            ctx = conv.tail(context_turns)
            out.append(
                {
                    "candidate_sub_intent": sub,
                    "conversation_id": row["conversation_id"],
                    "turn_idx": int(row["turn_idx"]),
                    "query": mask_pii(row["text"]),
                    "context": [{"speaker": s, "text": mask_pii(t)} for s, t in zip(ctx["speaker"], ctx["text"])],
                }
            )
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", default=RAW_CSV)
    ap.add_argument("--nrows", type=int, default=600_000)
    ap.add_argument("--per-pattern", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/interim/retrieval_candidates.jsonl")
    args = ap.parse_args(argv)
    cands = mine_candidates(args.csv, args.nrows, args.per_pattern, seed=args.seed)
    out = resolve_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"wrote {len(cands)} candidates to {out}")


if __name__ == "__main__":
    main()
