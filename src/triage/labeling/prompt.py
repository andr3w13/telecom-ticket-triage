"""Prompt and JSON schema for LLM (silver) labeling.

The prompt is built from ``configs/taxonomy.yaml`` (intent / sub-intent definitions) and the
rules of ``docs/annotation_guidelines.md`` + ``docs/guidelines_ner_urgency.md`` (P3):
  * sentiment: any complaint about a problem that affects the customer is ``negative``;
  * urgency: judged for the issue of the whole dialog, decision order critical -> high -> medium -> low;
  * entities: the LLM returns only ``{"text", "label"}``, char offsets are computed by code.

Few-shot examples are hand-written (never taken from the gold set).
"""

from __future__ import annotations

import json

from triage.utils import load_config

# Taxonomy revision 1.1 only merged sub-intents; answers of the v1 prompt are mapped by
# parse.merge_sub_intent, so the version (and the labeling cache) is kept.
PROMPT_VERSION = "v1"

_RULES = """\
SENTIMENT = the customer's tone in THIS message:
- negative: complains about a problem that affects them (even politely), or shows frustration, anger, worry, sarcasm.
- neutral: question, request, answer to the agent, fact without complaint or emotion.
- positive: thanks, satisfaction, praise (only if nothing negative needs action).

URGENCY = how fast an agent must act on the issue discussed in the dialog (use the context, not only this message).
Go top-down and stop at the first match:
1. critical: device/SIM stolen or lost, fraud or hacked account, emergency, total loss of ALL service ("no service at all"),
   or a repeat contact ("called before", "third time", "still not fixed") together with clear frustration.
2. high: a core service does not work (calls, mobile data, SMS, SIM, payment, roaming abroad), a money dispute or
   unexpected charge (amounts >= $100 are at least high), repeat contact without frustration, or "urgent/asap".
3. medium: degradation or a workaround exists (slow data, weak signal in one place, occasional drops), a secondary
   feature or app/accessory does not work (voicemail, hotspot, MMS, streaming app, smartwatch), an account action
   (cancel, change owner, update data), "why did my bill go up?".
4. low: question / information request / simple how-to, everything works; greetings and thanks are always low.
For the newer topics: a broken accessory / app / streaming / cloud / IoT service is usually medium (questions about
them are low); spam calls are medium; a hacked account or unauthorized purchases are critical; a privacy worry
without an incident is low.

ENTITIES: list of {"text": ..., "label": ...}; "text" MUST be copied exactly from the MESSAGE (not from the context).
Labels:
- SERVICE: telecom service or feature in question (internet, mobile data, data, calls, texts, SMS, voicemail, roaming,
  hotspot, caller ID, call forwarding, autopay, cloud backup, video streaming).
- DEVICE: device or model, SIM/eSIM (phone, tablet, router, smartwatch, SIM card, iPhone 12 Pro, Samsung Galaxy S21).
- TIME_PERIOD: when the problem started / how long / how often (yesterday, last week, monday, 3 days, the past two days).
- LOCATION: city, country, area or type of place (Chicago, Japan, downtown, home, office, basement, airport).
- AMOUNT: money or service volume ($45.99, 120 dollars, 10GB, 500 minutes).
- NETWORK_TECH: 3G/4G/5G, LTE, VoLTE, Wi-Fi, Wi-Fi calling, APN, Bluetooth.
- PLAN: named plan / package / add-on (unlimited plan, family plan, prepaid plan, 20GB plan, Premium Roaming Plan).
Span rules: no possessives/articles/prepositions ("my iPhone 13" -> "iPhone 13", "since monday" -> "monday");
no nested entities (take the longest: "10GB data plan" is one PLAN); no punctuation at the edges; do not tag generic
words (service, network, connection, signal, coverage, account, bill, plan, phone number), the operator name
"Union Mobile", operating systems (Android 11, iOS 14), vague places (my area, here), or masked tokens like <PIN>.
Return [] if there are no entities."""

_INTENT_RULES = """\
INTENT / SUB_INTENT = the topic of the customer's request in THIS message, read together with the context.
- Short answers to the agent ("It's an iPhone 12", "Yes, I tried restarting") get the topic of the ongoing issue from the context.
- If the customer accepts or asks about an offer from the agent, label the topic of that offer
  (e.g. agent offers a plan upgrade -> plan_change/switch_plan).
- Phone/tablet settings, Bluetooth pairing, software -> device_support; physical goods, accessories, repair,
  insurance, buying devices -> equipment; subscriptions/apps/IoT/streaming/cloud/VPN -> digital_services.
- Travel abroad -> roaming; international calls from home -> plan_change/add_on.
- Spam/scam/hacking/privacy -> security_fraud; lost or stolen device/SIM -> lost_stolen.
- other: thanks/goodbye without a request -> thanks; a greeting without a request, a topic unrelated to
  telecom, or a request whose topic cannot be determined even with the context -> off_topic."""

FEW_SHOT = [
    {
        "context": [{"speaker": "agent", "text": "Thank you for calling Union Mobile. How can I help you today?"}],
        "text": "Hi, my internet has been super slow since monday on my iPhone 13 and I'm really frustrated.",
        "answer": {
            "intent": "mobile_data", "sub_intent": "slow_speed", "sentiment": "negative", "urgency": "medium",
            "entities": [{"text": "internet", "label": "SERVICE"}, {"text": "monday", "label": "TIME_PERIOD"},
                         {"text": "iPhone 13", "label": "DEVICE"}],
        },
    },
    {
        "context": [
            {"speaker": "client", "text": "I'm going to Italy next week and I need data there."},
            {"speaker": "agent", "text": "Sure. Do you want to add our Travel Pass for $10 per day?"},
        ],
        "text": "How much would that be for two weeks? I'll mostly use maps and WhatsApp.",
        "answer": {
            "intent": "roaming", "sub_intent": "activate_roaming", "sentiment": "neutral", "urgency": "low",
            "entities": [{"text": "two weeks", "label": "TIME_PERIOD"}],
        },
    },
    {
        "context": [{"speaker": "agent", "text": "Can you verify the account PIN for me?"}],
        "text": "I already called twice about this! Someone used my account to buy a $900 phone, this is fraud.",
        "answer": {
            "intent": "security_fraud", "sub_intent": "account_compromised", "sentiment": "negative", "urgency": "critical",
            "entities": [{"text": "$900", "label": "AMOUNT"}, {"text": "phone", "label": "DEVICE"}],
        },
    },
    {
        "context": [{"speaker": "agent", "text": "Your replacement case will arrive in 3 days. Anything else?"}],
        "text": "No, that's all. Thank you so much for your help, Maria!",
        "answer": {
            "intent": "other", "sub_intent": "thanks", "sentiment": "positive", "urgency": "low", "entities": [],
        },
    },
]


def taxonomy_block(taxonomy: dict) -> str:
    """Human-readable list of intents and sub-intents with definitions."""
    lines = []
    idesc = taxonomy.get("intent_descriptions", {})
    sdesc = taxonomy.get("sub_intent_descriptions", {})
    for intent, subs in taxonomy["intents"].items():
        lines.append(f"* {intent}: {idesc.get(intent, '')}")
        for sub in subs:
            lines.append(f"    - {sub}: {sdesc.get(intent, {}).get(sub, '')}")
    return "\n".join(lines)


def system_prompt(taxonomy: dict | None = None) -> str:
    """The full system prompt (taxonomy + rules + output format)."""
    taxonomy = taxonomy or load_config("taxonomy")
    return (
        "You annotate customer messages from a telecom support chat (operator \"Union Mobile\") for a ticket-triage "
        "dataset. You get the last turns of the dialog as CONTEXT and the customer's MESSAGE to label.\n\n"
        "TAXONOMY (intent -> sub_intents):\n"
        f"{taxonomy_block(taxonomy)}\n\n"
        f"{_INTENT_RULES}\n\n{_RULES}\n\n"
        "OUTPUT: only one JSON object, no comments, no markdown:\n"
        '{"intent": "...", "sub_intent": "...", "sentiment": "...", "urgency": "...", '
        '"entities": [{"text": "...", "label": "..."}]}\n'
        "sub_intent must belong to the chosen intent. Masked tokens like <PIN>, <PHONE>, <NAME>, <ID> are PII placeholders."
    )


def user_prompt(text: str, context: list[dict] | None = None) -> str:
    """Render one example (context + message)."""
    ctx = context or []
    ctx_lines = "\n".join(f"[{t['speaker']}] {t['text']}" for t in ctx) or "(start of the dialog)"
    return f"CONTEXT:\n{ctx_lines}\n\nMESSAGE:\n{text}"


def build_messages(text: str, context: list[dict] | None = None, taxonomy: dict | None = None,
                   few_shot: bool = True) -> list[dict]:
    """Chat messages (system, few-shot pairs, user) for one example."""
    msgs = [{"role": "system", "content": system_prompt(taxonomy)}]
    if few_shot:
        for ex in FEW_SHOT:
            msgs.append({"role": "user", "content": user_prompt(ex["text"], ex["context"])})
            msgs.append({"role": "assistant", "content": json.dumps(ex["answer"], ensure_ascii=False)})
    msgs.append({"role": "user", "content": user_prompt(text, context)})
    return msgs


def json_schema(taxonomy: dict | None = None) -> dict:
    """JSON schema of the answer (used for guided decoding in vLLM and for documentation)."""
    taxonomy = taxonomy or load_config("taxonomy")
    all_subs = sorted({s for subs in taxonomy["intents"].values() for s in subs})
    return {
        "type": "object",
        "properties": {
            "intent": {"type": "string", "enum": list(taxonomy["intents"])},
            "sub_intent": {"type": "string", "enum": all_subs},
            "sentiment": {"type": "string", "enum": taxonomy["sentiment"]},
            "urgency": {"type": "string", "enum": taxonomy["urgency"]},
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "label": {"type": "string", "enum": taxonomy["entities"]},
                    },
                    "required": ["text", "label"],
                },
            },
        },
        "required": ["intent", "sub_intent", "sentiment", "urgency", "entities"],
    }
