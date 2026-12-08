"""Assemble ``data/eval/retrieval_dev.jsonl`` from manually labeled corpus candidates + paraphrases.

All labels below were assigned by hand (P4) after reading each candidate turn and its context.
To rebuild the file exactly (the candidate list depends on these parameters)::

    PYTHONPATH=src python -m triage.retrieval.eval_candidates --nrows 600000 --per-pattern 7 --seed 42 \
        --out data/interim/retrieval_candidates.jsonl
    PYTHONPATH=src python -m triage.retrieval.build_dev_set \
        --candidates data/interim/retrieval_candidates.jsonl --out data/eval/retrieval_dev.jsonl

Candidate indices refer to the line number (0-based) in the candidates file.

To extend the set, mine new candidates (another seed), read them, and add new entries; keep
the old ids stable so that metric files stay comparable.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from triage.retrieval.kb import resolve_path

# candidate index -> (intent, sub_intent, relevant_kb_ids)   (manual labels, P4)
CORPUS = {
    0: ("network_coverage", "no_signal", ["KB-001"]),
    2: ("network_coverage", "no_signal", ["KB-001"]),
    3: ("network_coverage", "no_signal", ["KB-001"]),
    5: ("network_coverage", "weak_signal_area", ["KB-005", "KB-001"]),
    6: ("network_coverage", "no_signal", ["KB-001", "KB-016"]),
    11: ("network_coverage", "weak_signal_area", ["KB-002", "KB-003"]),
    12: ("call_quality", "dropped_calls", ["KB-007", "KB-002"]),
    14: ("network_coverage", "outage", ["KB-003", "KB-001"]),
    16: ("network_coverage", "outage", ["KB-003", "KB-001"]),
    18: ("network_coverage", "outage", ["KB-003", "KB-001"]),
    19: ("network_coverage", "outage", ["KB-003"]),
    20: ("network_coverage", "outage", ["KB-003"]),
    21: ("call_quality", "dropped_calls", ["KB-007"]),
    23: ("call_quality", "dropped_calls", ["KB-007", "KB-002"]),
    25: ("call_quality", "dropped_calls", ["KB-007"]),
    27: ("call_quality", "dropped_calls", ["KB-007", "KB-016"]),
    29: ("call_quality", "poor_audio", ["KB-009", "KB-007"]),
    32: ("call_quality", "poor_audio", ["KB-009", "KB-010"]),
    33: ("call_quality", "poor_audio", ["KB-010"]),
    34: ("call_quality", "poor_audio", ["KB-010"]),
    36: ("billing", "unexpected_charge", ["KB-029"]),
    37: ("roaming", "activate_roaming", ["KB-055", "KB-056"]),
    38: ("plan_change", "add_on", ["KB-049", "KB-013"]),
    41: ("roaming", "activate_roaming", ["KB-055", "KB-056"]),
    42: ("roaming", "roaming_not_working", ["KB-058", "KB-057"]),
    44: ("mobile_data", "no_internet", ["KB-014"]),
    46: ("mobile_data", "no_internet", ["KB-014", "KB-007"]),
    48: ("network_coverage", "no_signal", ["KB-001", "KB-003"]),
    49: ("mobile_data", "data_limit", ["KB-017", "KB-019"]),
    54: ("mobile_data", "slow_speed", ["KB-016", "KB-017"]),
    55: ("mobile_data", "slow_speed", ["KB-016", "KB-017"]),
    57: ("mobile_data", "no_internet", ["KB-018"]),
    58: ("mobile_data", "no_internet", ["KB-018", "KB-084"]),
    59: ("mobile_data", "no_internet", ["KB-018", "KB-058"]),
    61: ("mobile_data", "no_internet", ["KB-018"]),
    64: ("plan_change", "switch_plan", ["KB-046", "KB-020"]),
    65: ("mobile_data", "data_limit", ["KB-019", "KB-017"]),
    66: ("mobile_data", "data_limit", ["KB-021", "KB-017"]),
    67: ("roaming", "roaming_charges", ["KB-060", "KB-056"]),
    68: ("mobile_data", "data_limit", ["KB-019", "KB-021"]),
    69: ("mobile_data", "data_limit", ["KB-019", "KB-021", "KB-017"]),
    70: ("messaging", "sms_not_sent", ["KB-022", "KB-011"]),
    73: ("device_support", "call_features", ["KB-081"]),
    75: ("account", "access_pin", ["KB-075"]),
    80: ("messaging", "sms_not_sent", ["KB-026", "KB-085"]),
    82: ("messaging", "sms_not_sent", ["KB-026"]),
    85: ("billing", "unexpected_charge", ["KB-028", "KB-027"]),
    86: ("billing", "unexpected_charge", ["KB-027", "KB-029"]),
    87: ("billing", "unexpected_charge", ["KB-029"]),
    88: ("mobile_data", "data_limit", ["KB-019", "KB-028", "KB-021"]),
    91: ("billing", "refund", ["KB-034", "KB-029"]),
    92: ("billing", "refund", ["KB-034", "KB-027"]),
    94: ("billing", "bill_explanation", ["KB-031", "KB-019"]),
    95: ("billing", "unexpected_charge", ["KB-027", "KB-030"]),
    98: ("billing", "unexpected_charge", ["KB-027", "KB-031"]),
    100: ("billing", "refund", ["KB-029", "KB-034"]),
    104: ("billing", "refund", ["KB-034", "KB-049"]),
    105: ("billing", "refund", ["KB-034", "KB-049"]),
    107: ("payment", "payment_failed", ["KB-038", "KB-039"]),
    112: ("payment", "payment_setup", ["KB-041", "KB-039"]),
    113: ("payment", "payment_setup", ["KB-040"]),
    116: ("payment", "payment_setup", ["KB-040"]),
    117: ("payment", "payment_setup", ["KB-040", "KB-054"]),
    119: ("payment", "payment_setup", ["KB-040", "KB-054"]),
    126: ("mobile_data", "data_limit", ["KB-020", "KB-043"]),
    127: ("equipment", "purchase_upgrade", ["KB-047", "KB-106"]),
    128: ("plan_change", "switch_plan", ["KB-046", "KB-048"]),
    130: ("plan_change", "switch_plan", ["KB-046"]),
    133: ("equipment", "purchase_upgrade", ["KB-047", "KB-106"]),
    134: ("plan_change", "switch_plan", ["KB-048"]),
    136: ("plan_change", "switch_plan", ["KB-048"]),
    140: ("plan_change", "switch_plan", ["KB-048"]),
    141: ("plan_change", "switch_plan", ["KB-046", "KB-050", "KB-051"]),
    142: ("plan_change", "add_on", ["KB-050"]),
    144: ("plan_change", "plan_info", ["KB-051", "KB-050"]),
    145: ("plan_change", "add_on", ["KB-049"]),
    146: ("plan_change", "switch_plan", ["KB-046", "KB-048"]),
    150: ("plan_change", "plan_info", ["KB-054"]),
    152: ("plan_change", "plan_info", ["KB-054"]),
    154: ("plan_change", "plan_info", ["KB-053"]),
    155: ("roaming", "activate_roaming", ["KB-056", "KB-055"]),
    156: ("roaming", "activate_roaming", ["KB-055"]),
    157: ("roaming", "roaming_not_working", ["KB-057", "KB-007"]),
    160: ("roaming", "roaming_charges", ["KB-056"]),
    162: ("roaming", "roaming_not_working", ["KB-057", "KB-058"]),
    163: ("roaming", "roaming_not_working", ["KB-058", "KB-055"]),
    165: ("roaming", "roaming_not_working", ["KB-058"]),
    166: ("roaming", "roaming_not_working", ["KB-057", "KB-058"]),
    167: ("lost_stolen", "block_sim", ["KB-098", "KB-063"]),
    168: ("roaming", "roaming_not_working", ["KB-058"]),
    169: ("roaming", "roaming_charges", ["KB-056"]),
    171: ("roaming", "roaming_charges", ["KB-060"]),
    172: ("roaming", "roaming_charges", ["KB-056", "KB-060"]),
    174: ("roaming", "roaming_charges", ["KB-056", "KB-060"]),
    175: ("roaming", "roaming_charges", ["KB-059", "KB-056"]),
    177: ("sim_esim", "activation", ["KB-061", "KB-085", "KB-062"]),
    178: ("sim_esim", "activation", ["KB-062", "KB-061"]),
    182: ("sim_esim", "activation", ["KB-062", "KB-061", "KB-085"]),
    183: ("sim_esim", "replacement", ["KB-063"]),
    185: ("sim_esim", "replacement", ["KB-063"]),
    186: ("sim_esim", "replacement", ["KB-063", "KB-064"]),
    188: ("sim_esim", "replacement", ["KB-063"]),
    189: ("sim_esim", "replacement", ["KB-063"]),
    191: ("sim_esim", "activation", ["KB-067"]),
    192: ("sim_esim", "activation", ["KB-067"]),
    195: ("sim_esim", "activation", ["KB-067", "KB-068"]),
    199: ("account", "account_management", ["KB-070"]),
    204: ("account", "access_pin", ["KB-073"]),
    218: ("account", "account_management", ["KB-078"]),
    219: ("account", "account_management", ["KB-078"]),
    220: ("account", "account_management", ["KB-078"]),
    221: ("account", "account_management", ["KB-079"]),
    222: ("account", "account_management", ["KB-078", "KB-096"]),
    223: ("account", "account_management", ["KB-078", "KB-096"]),
    224: ("lost_stolen", "block_sim", ["KB-098"]),
    225: ("device_support", "call_features", ["KB-091"]),
    226: ("device_support", "call_features", ["KB-091"]),
    227: ("security_fraud", "spam_scam", ["KB-092"]),
    228: ("security_fraud", "spam_scam", ["KB-092"]),
    229: ("account", "account_management", ["KB-071", "KB-092"]),
    231: ("device_support", "call_features", ["KB-091"]),
    232: ("device_support", "call_features", ["KB-082"]),
    235: ("device_support", "call_features", ["KB-082"]),
    236: ("device_support", "call_features", ["KB-080", "KB-081"]),
    237: ("device_support", "call_features", ["KB-081"]),
    238: ("device_support", "call_features", ["KB-082"]),
    239: ("device_support", "hotspot", ["KB-083"]),
    240: ("device_support", "hotspot", ["KB-084"]),
    241: ("device_support", "hotspot", ["KB-084"]),
    243: ("roaming", "activate_roaming", ["KB-056"]),
    246: ("device_support", "settings", ["KB-086"]),
    258: ("plan_change", "plan_info", ["KB-094"]),
    260: ("account", "account_management", ["KB-096"]),
    262: ("account", "account_management", ["KB-096", "KB-078"]),
    263: ("account", "account_management", ["KB-096", "KB-078"]),
    265: ("account", "account_management", ["KB-096"]),
    266: ("account", "account_management", ["KB-096"]),
    267: ("lost_stolen", "block_sim", ["KB-098"]),
    268: ("lost_stolen", "block_sim", ["KB-098", "KB-099"]),
    270: ("lost_stolen", "block_sim", ["KB-098"]),
    272: ("lost_stolen", "block_sim", ["KB-098", "KB-099"]),
    274: ("lost_stolen", "device_blocking", ["KB-099"]),
    275: ("lost_stolen", "device_blocking", ["KB-099"]),
    280: ("mobile_data", "data_limit", ["KB-019"]),
}
# Real corpus requests that were NOT covered by KB v0 (taxonomy v0). With KB v1 (KB-103..KB-120)
# several became answerable: those have a non-empty relevant list. The block stays here, in the
# same order, so that the ids of all rows (dev-239..dev-251) do not change.
# value: (intent, sub_intent, relevant_kb_ids); [] = still unanswerable (kb/source/not_covered.yaml)
CORPUS_NOT_IN_KB_V0 = {
    17: ("network_coverage", "outage", []),                                # power outage
    50: ("digital_services", "cloud_storage", ["KB-115"]),                 # cloud storage speed
    99: ("digital_services", "streaming_tv", ["KB-114"]),                  # game subscription refund
    101: ("billing", "refund", []),                                        # developer API refund
    108: ("digital_services", "mobile_payments", ["KB-118"]),              # contactless payment in a shop
    111: ("payment", "payment_failed", []),                                # in-app purchase, own card declined
    121: ("equipment", "accessories", ["KB-107", "KB-103"]),               # higher-capacity battery
    125: ("device_support", "settings", ["KB-103"]),                       # battery drain
    151: ("equipment", "accessories", ["KB-107"]),                         # accessory discounts
    200: ("security_fraud", "privacy_concern", []),                        # cyber insurance
    206: ("digital_services", "cloud_storage", ["KB-115"]),                # cloud account password
    269: ("equipment", "insurance_claim", ["KB-110", "KB-098"]),           # insurance claim for stolen phone
    273: ("equipment", "accessories", ["KB-107"]),                         # buy replacement charger
}
# Candidates added for taxonomy v1 (eval_candidates PATTERNS appended at the end: indices 281+).
# Skipped: 282, 349 (business PBX), 292 (same text as 125), 298 (TV / non-phone device), 295, 299,
# 308, 339, 343, 350, 358, 367, 369, 371, 381, 385, 387, 388, 392, 397 (vague, off-topic or no
# request), 366 (duplicate of 365). [] = unanswerable.
CORPUS_V1 = {
    281: ("device_support", "call_features", ["KB-091"]),
    283: ("device_support", "call_features", ["KB-091"]),
    284: ("device_support", "call_features", ["KB-091"]),
    285: ("device_support", "call_features", ["KB-105"]),
    286: ("device_support", "call_features", ["KB-105"]),
    287: ("device_support", "call_features", ["KB-105"]),
    288: ("device_support", "settings", ["KB-103"]),
    289: ("device_support", "settings", ["KB-103", "KB-109"]),
    290: ("equipment", "accessories", ["KB-108"]),
    291: ("device_support", "settings", ["KB-103", "KB-109"]),
    293: ("equipment", "repair_warranty", ["KB-109", "KB-103"]),
    294: ("device_support", "settings", ["KB-103"]),
    296: ("device_support", "settings", ["KB-104", "KB-108"]),
    297: ("device_support", "settings", ["KB-104", "KB-108"]),
    300: ("device_support", "settings", ["KB-104", "KB-108"]),
    301: ("device_support", "settings", ["KB-104", "KB-105"]),
    302: ("equipment", "purchase_upgrade", ["KB-106"]),
    303: ("security_fraud", "privacy_concern", ["KB-072"]),
    304: ("equipment", "purchase_upgrade", ["KB-106"]),
    305: ("equipment", "accessories", ["KB-107", "KB-106"]),
    306: ("equipment", "trade_in_return", ["KB-111", "KB-106"]),
    307: ("equipment", "purchase_upgrade", []),                            # credit limit increase
    309: ("equipment", "accessories", ["KB-108", "KB-106"]),
    310: ("equipment", "accessories", ["KB-107", "KB-118"]),
    311: ("equipment", "accessories", ["KB-107"]),
    312: ("equipment", "accessories", ["KB-107"]),
    313: ("equipment", "accessories", ["KB-107"]),
    314: ("equipment", "trade_in_return", ["KB-112"]),
    315: ("equipment", "accessories", ["KB-108"]),
    316: ("equipment", "insurance_claim", ["KB-110", "KB-109"]),
    317: ("equipment", "repair_warranty", ["KB-109"]),
    318: ("equipment", "repair_warranty", ["KB-109"]),
    319: ("equipment", "repair_warranty", ["KB-109"]),
    320: ("equipment", "insurance_claim", ["KB-110", "KB-109"]),
    321: ("equipment", "repair_warranty", ["KB-109", "KB-110"]),
    322: ("equipment", "repair_warranty", ["KB-109", "KB-110"]),
    323: ("equipment", "insurance_claim", ["KB-110"]),
    324: ("equipment", "insurance_claim", ["KB-110"]),
    325: ("equipment", "insurance_claim", ["KB-110"]),
    326: ("equipment", "insurance_claim", ["KB-110"]),
    327: ("equipment", "insurance_claim", ["KB-110"]),
    328: ("equipment", "insurance_claim", ["KB-110", "KB-109"]),
    329: ("equipment", "insurance_claim", ["KB-110", "KB-047"]),
    330: ("equipment", "trade_in_return", ["KB-111", "KB-107"]),
    331: ("equipment", "trade_in_return", ["KB-111", "KB-106"]),
    332: ("equipment", "trade_in_return", ["KB-111"]),
    333: ("equipment", "trade_in_return", ["KB-111"]),
    334: ("equipment", "trade_in_return", ["KB-111"]),
    335: ("equipment", "trade_in_return", ["KB-111"]),
    336: ("equipment", "trade_in_return", ["KB-111", "KB-106"]),
    337: ("plan_change", "switch_plan", ["KB-046"]),
    338: ("digital_services", "streaming_tv", []),                         # report content in a game
    340: ("billing", "unexpected_charge", ["KB-114", "KB-029"]),
    341: ("digital_services", "streaming_tv", ["KB-113"]),
    342: ("digital_services", "streaming_tv", ["KB-113", "KB-016"]),
    344: ("digital_services", "cloud_storage", ["KB-115"]),
    345: ("digital_services", "streaming_tv", ["KB-114"]),
    346: ("digital_services", "cloud_storage", ["KB-115"]),
    347: ("digital_services", "cloud_storage", ["KB-115"]),
    348: ("digital_services", "cloud_storage", ["KB-115"]),
    351: ("digital_services", "iot_smart_home", ["KB-116"]),
    352: ("digital_services", "iot_smart_home", ["KB-116", "KB-115"]),
    353: ("digital_services", "iot_smart_home", ["KB-116"]),
    354: ("digital_services", "iot_smart_home", ["KB-116"]),
    355: ("digital_services", "cloud_storage", ["KB-115", "KB-116"]),
    356: ("digital_services", "iot_smart_home", ["KB-116"]),
    357: ("digital_services", "cloud_storage", ["KB-115", "KB-116"]),
    359: ("digital_services", "apps_issue", ["KB-117"]),
    360: ("digital_services", "apps_issue", ["KB-117"]),
    361: ("digital_services", "apps_issue", ["KB-117", "KB-014"]),
    362: ("digital_services", "apps_issue", ["KB-117"]),
    363: ("digital_services", "apps_issue", ["KB-117", "KB-115"]),
    364: ("digital_services", "apps_issue", ["KB-117"]),
    365: ("digital_services", "mobile_payments", ["KB-118"]),
    368: ("digital_services", "mobile_payments", ["KB-118"]),
    370: ("digital_services", "mobile_payments", ["KB-118"]),
    372: ("digital_services", "security_services", []),                    # parental controls on AR glasses
    373: ("digital_services", "security_services", ["KB-119", "KB-115"]),
    374: ("digital_services", "security_services", ["KB-119"]),
    375: ("digital_services", "security_services", ["KB-119"]),
    376: ("digital_services", "security_services", ["KB-119"]),
    377: ("digital_services", "security_services", ["KB-119"]),
    378: ("digital_services", "security_services", ["KB-119"]),
    379: ("security_fraud", "spam_scam", ["KB-120"]),
    380: ("security_fraud", "spam_scam", ["KB-120"]),
    382: ("security_fraud", "spam_scam", ["KB-120"]),
    383: ("security_fraud", "spam_scam", ["KB-120"]),
    384: ("security_fraud", "spam_scam", ["KB-120"]),
    386: ("security_fraud", "account_compromised", []),                    # cyber insurance
    389: ("security_fraud", "account_compromised", ["KB-118", "KB-030"]),
    390: ("security_fraud", "privacy_concern", ["KB-072", "KB-115"]),
    391: ("lost_stolen", "block_sim", ["KB-098", "KB-110"]),
    393: ("security_fraud", "privacy_concern", ["KB-072"]),
    394: ("security_fraud", "privacy_concern", ["KB-072", "KB-119"]),
    395: ("security_fraud", "privacy_concern", []),                        # cyber insurance
    396: ("security_fraud", "privacy_concern", ["KB-072"]),
    398: ("security_fraud", "account_compromised", ["KB-102", "KB-074"]),
    399: ("security_fraud", "privacy_concern", ["KB-072", "KB-117"]),
}
TEXT_FIXES = {
    237: ("Hi, I name is Mona and I'm", "Hi, I'm"),
    270: ("Hi,ina, I'm", "Hi, I'm"),
}

# Paraphrases written by P4 in customer voice (avoiding article titles on purpose).
P = [
    ("Ever since this morning my phone just says SOS in the top corner and I can't call anyone", "network_coverage", "no_signal", ["KB-001"]),
    ("I have zero bars everywhere I go today, even downtown", "network_coverage", "no_signal", ["KB-001", "KB-003"]),
    ("the reception at my office building on 5th street is terrible, one bar at most", "network_coverage", "weak_signal_area", ["KB-002", "KB-006"]),
    ("my parents' house in the countryside barely gets any coverage, calls break up all the time", "network_coverage", "weak_signal_area", ["KB-002"]),
    ("is the network down near the airport? nobody in my family has service", "network_coverage", "outage", ["KB-003"]),
    ("we had no service for two whole days last week, will I get some money back on my bill?", "network_coverage", "outage", ["KB-004"]),
    ("I pay for 5G but my phone only ever shows LTE", "network_coverage", "weak_signal_area", ["KB-005"]),
    ("as soon as I walk into my apartment the signal disappears, outside it's fine", "network_coverage", "weak_signal_area", ["KB-006", "KB-090"]),
    ("my calls cut off every time I leave the house and my phone switches from wifi", "call_quality", "dropped_calls", ["KB-008"]),
    ("calls get disconnected after a minute or two, happens several times a day", "call_quality", "dropped_calls", ["KB-007"]),
    ("people tell me I sound like a robot on the phone and there's crackling", "call_quality", "poor_audio", ["KB-009"]),
    ("nobody can hear me when I call them but I hear them fine", "call_quality", "poor_audio", ["KB-010"]),
    ("whenever I dial a number it immediately says the call cannot be completed", "call_quality", "cannot_call", ["KB-011"]),
    ("my friends say my phone never rings and they go right to my voicemail", "call_quality", "cannot_call", ["KB-012"]),
    ("I'm trying to call my grandmother in Italy from home and it won't connect", "call_quality", "cannot_call", ["KB-013"]),
    ("internet only works on wifi, on cellular nothing loads at all", "mobile_data", "no_internet", ["KB-014"]),
    ("youtube won't load on cellular but safari works fine", "mobile_data", "no_internet", ["KB-015"]),
    ("pages take forever to load on 4G and videos buffer constantly", "mobile_data", "slow_speed", ["KB-016"]),
    ("got a text saying my high speed data is used up and now everything crawls", "mobile_data", "data_limit", ["KB-017"]),
    ("I put your sim in my unlocked phone and mobile internet doesn't work, maybe wrong access point name?", "mobile_data", "apn_settings", ["KB-018"]),
    ("how can I see how many gigs I have left this month", "mobile_data", "data_limit", ["KB-019"]),
    ("I ran out of data and I need more right now, can I buy an extra pack", "mobile_data", "data_limit", ["KB-020"]),
    ("my data runs out in two weeks, how do I make it last longer", "mobile_data", "data_limit", ["KB-021"]),
    ("my messages won't send, there's a red exclamation mark next to them", "messaging", "sms_not_sent", ["KB-022"]),
    ("I can't text my brother who lives in Canada", "messaging", "sms_not_sent", ["KB-023"]),
    ("since I switched from my iPhone to a Samsung I don't get texts from iPhone users", "messaging", "sms_not_received", ["KB-024"]),
    ("my bank's one-time code never arrives by text", "messaging", "sms_not_received", ["KB-025"]),
    ("group chats are broken and photos people send me won't download", "messaging", "mms", ["KB-026"]),
    ("there's a $15 charge on my statement and I have no idea what it is", "billing", "unexpected_charge", ["KB-027"]),
    ("I got billed an overage fee for data this month, that seems wrong", "billing", "unexpected_charge", ["KB-028"]),
    ("someone opened two new lines on my account that I never ordered", "security_fraud", "account_compromised", ["KB-030", "KB-102"]),
    ("can someone walk me through what each section of my statement means", "billing", "bill_explanation", ["KB-031"]),
    ("my first bill is way more than the monthly price I signed up for", "billing", "bill_explanation", ["KB-032"]),
    ("why is my bill $12 higher than the advertised price, what are all these fees", "billing", "bill_explanation", ["KB-033"]),
    ("you promised me a credit last month, I want my money back", "billing", "refund", ["KB-034"]),
    ("my card was charged two times for the same bill", "billing", "refund", ["KB-035"]),
    ("I closed my account mid month, do I get the unused part back", "billing", "refund", ["KB-036"]),
    ("the app keeps rejecting my visa card when I try to pay", "payment", "payment_failed", ["KB-037"]),
    ("I paid yesterday but my account still shows I owe the full amount", "payment", "payment_failed", ["KB-038"]),
    ("my phone got cut off because I'm behind on payments, can I pay half now", "payment", "payment_failed", ["KB-039"]),
    ("my automatic payment bounced this month", "payment", "autopay", ["KB-041"]),
    ("I want to stop the automatic withdrawals from my bank", "payment", "autopay", ["KB-042"]),
    ("how do I put more credit on my pay as you go phone", "payment", "top_up", ["KB-043"]),
    ("I bought a refill voucher but the code says it's invalid", "payment", "top_up", ["KB-044"]),
    ("my bank sent me a new card, how do I replace the old one on my account", "payment", "autopay", ["KB-045"]),
    ("I want to move to the unlimited plan", "plan_change", "upgrade", ["KB-046"]),
    ("am I eligible for the new iPhone yet and can I trade in my old one", "equipment", "purchase_upgrade", ["KB-047", "KB-111"]),
    ("I barely use my phone, I want a cheaper monthly plan", "plan_change", "downgrade", ["KB-048"]),
    ("please remove the international calling feature I added last month", "plan_change", "add_on", ["KB-049"]),
    ("I want to add my son to my account with his own number", "plan_change", "add_on", ["KB-050"]),
    ("does my current plan include hotspot and roaming?", "plan_change", "plan_info", ["KB-051"]),
    ("do you have a plan just for my iPad?", "plan_change", "plan_info", ["KB-052"]),
    ("I didn't use all my gigabytes last month, do they carry over?", "plan_change", "plan_info", ["KB-053"]),
    ("going to Mexico next month, what do I need to do so my phone works there", "roaming", "activate_roaming", ["KB-055"]),
    ("how much is a day pass for using my phone in France", "roaming", "activate_roaming", ["KB-056"]),
    ("just landed in London and my phone has no service at all", "roaming", "roaming_not_working", ["KB-057"]),
    ("I'm in Germany, I can call but no internet even though data roaming is on", "roaming", "roaming_not_working", ["KB-058"]),
    ("came back from vacation to a $300 bill for roaming", "roaming", "roaming_charges", ["KB-059"]),
    ("can I just buy a local sim card when I travel to Thailand", "roaming", "roaming_charges", ["KB-060", "KB-093"]),
    ("I got the new sim in the mail, what do I do with it", "sim_esim", "activation", ["KB-061"]),
    ("my sim card is cracked and the phone doesn't read it anymore", "sim_esim", "replacement", ["KB-063", "KB-064"]),
    ("phone keeps saying no sim card inserted", "sim_esim", "replacement", ["KB-064"]),
    ("my kid typed the wrong pin three times and now it wants a puk", "sim_esim", "replacement", ["KB-065"]),
    ("how do I get rid of the sim pin prompt every time I restart", "sim_esim", "replacement", ["KB-066"]),
    ("how do I move my esim to my new iphone 15", "sim_esim", "activation", ["KB-068"]),
    ("I reset my phone and the esim is gone", "sim_esim", "activation", ["KB-069"]),
    ("I moved to a new apartment, need to update my address", "account", "personal_data", ["KB-070"]),
    ("can I request all the personal data you store about me", "security_fraud", "privacy_concern", ["KB-072"]),
    ("I can't remember the security pin on my account", "account", "access_pin", ["KB-073"]),
    ("the app says my password is wrong and now I'm locked out", "account", "access_pin", ["KB-074"]),
    ("I want to hand over my line to my daughter, she'll pay for it from now on", "account", "ownership", ["KB-076"]),
    ("can my husband be allowed to manage our account too", "account", "ownership", ["KB-077"]),
    ("I'm going overseas for 3 months, can I pause my line without losing the number", "account", "cancellation", ["KB-079"]),
    ("how do I set up my voicemail box for the first time", "device_support", "voicemail", ["KB-080"]),
    ("forgot the password for my voicemail", "device_support", "voicemail", ["KB-081"]),
    ("how do I share my phone's internet with my laptop", "device_support", "hotspot", ["KB-083"]),
    ("will the phone I bought on amazon work with your network?", "device_support", "new_device_setup", ["KB-087"]),
    ("how do I check for a system update on my android", "device_support", "settings", ["KB-088"]),
    ("I want to make calls over my home wifi", "device_support", "call_features", ["KB-090"]),
    ("I keep getting robocalls all day long", "security_fraud", "spam_scam", ["KB-092"]),
    ("I paid off my phone and want to use it with another carrier's sim", "device_support", "settings", ["KB-093"]),
    ("I'm moving from another carrier and want to bring my number with me", "plan_change", "plan_info", ["KB-094"]),
    ("my number transfer from my old carrier still isn't done after 4 days", "plan_change", "plan_info", ["KB-095"]),
    ("I need the transfer pin so my new carrier can take my number", "account", "cancellation", ["KB-096"]),
    ("I already moved my number to another company but I still got a bill from you", "account", "cancellation", ["KB-097"]),
    ("someone stole my phone on the bus an hour ago", "lost_stolen", "block_sim", ["KB-098"]),
    ("can you blacklist my stolen phone so the thief can't use it", "lost_stolen", "device_blocking", ["KB-100"]),
    ("I found my phone that I reported lost, can you turn the line back on", "lost_stolen", "block_sim", ["KB-101"]),
    ("I got a text that my sim was changed and now I have no service, I didn't do that", "security_fraud", "account_compromised", ["KB-102"]),
]
# Short follow-up turns whose meaning comes from the context (tests query building).
P_CTX = [
    ("yes, still nothing", [{"speaker": "client", "text": "my phone has no service since this morning"}, {"speaker": "agent", "text": "Have you tried turning airplane mode on and off?"}], "network_coverage", "no_signal", ["KB-001"]),
    ("it happens all the time, even right now", [{"speaker": "client", "text": "my calls keep dropping in the middle of conversations"}, {"speaker": "agent", "text": "How often does this happen?"}], "call_quality", "dropped_calls", ["KB-007"]),
    ("no, it didn't help", [{"speaker": "client", "text": "my picture messages are not sending to my group chat"}, {"speaker": "agent", "text": "Can you try restarting the phone?"}], "messaging", "mms", ["KB-026"]),
    ("yes please do that", [{"speaker": "client", "text": "I would like to cancel my autopay"}, {"speaker": "agent", "text": "I can turn off AutoPay for you, shall I go ahead?"}], "payment", "autopay", ["KB-042"]),
    ("Spain, next Tuesday", [{"speaker": "client", "text": "I need roaming turned on for my trip"}, {"speaker": "agent", "text": "Sure, where are you travelling and when?"}], "roaming", "activate_roaming", ["KB-055"]),
]
# Questions about topics absent from KB v0, written by P4 (not identical to not_covered.yaml examples).
# Same as CORPUS_NOT_IN_KB_V0: kept in place (ids dev-252..dev-263); [] = still unanswerable in KB v1.
P_NOT_IN_KB_V0 = [
    ("my screen is cracked, does my protection plan cover the repair?", "equipment", "insurance_claim", ["KB-110", "KB-109"]),
    ("can you tell me the opening hours of your store on main street", "other", "off_topic", []),
    ("my home fiber router keeps losing connection", "mobile_data", "no_internet", []),
    ("I want to complain about the agent who hung up on me yesterday", "other", "off_topic", []),
    ("why did you reject my credit application for a phone on installments", "equipment", "purchase_upgrade", []),
    ("how do I turn on parental controls to block websites on my son's phone", "digital_services", "security_services", ["KB-119"]),
    ("my smartwatch fitness app doesn't count steps correctly", "digital_services", "apps_issue", ["KB-117"]),
    ("I need a copy of my call logs for a court case", "security_fraud", "privacy_concern", []),
    ("my phone overheats when I play games", "device_support", "settings", ["KB-103"]),
    ("does your company recycle old phones?", "equipment", "trade_in_return", ["KB-111"]),
    ("the soil sensors on my farm keep losing their data connection", "digital_services", "iot_smart_home", ["KB-116"]),
    ("google pay doesn't work at the checkout anymore", "digital_services", "mobile_payments", ["KB-118"]),
]
# Paraphrases for the sub-intents added in taxonomy v1 (customer voice, avoiding article titles).
P_V1 = [
    ("my phone is dead by lunchtime even though I charged it all night", "device_support", "settings", ["KB-103"]),
    ("my car stopped connecting to my phone over bluetooth", "device_support", "settings", ["KB-104"]),
    ("how do I bring a third person into the call I'm on", "device_support", "call_features", ["KB-105"]),
    ("people say my calls show up as no caller id", "device_support", "call_features", ["KB-105"]),
    ("it's been a week and the phone I ordered still hasn't shown up", "equipment", "purchase_upgrade", ["KB-106"]),
    ("can I pay off the new galaxy monthly instead of all at once", "equipment", "purchase_upgrade", ["KB-106"]),
    ("do you sell a wireless charging pad for the pixel 8", "equipment", "accessories", ["KB-107"]),
    ("the earbuds I bought from you stopped charging after a month", "equipment", "accessories", ["KB-108"]),
    ("my phone fell in the pool and won't turn on now", "equipment", "repair_warranty", ["KB-109", "KB-110"]),
    ("a green line appeared across my screen, is that covered by the warranty", "equipment", "repair_warranty", ["KB-109"]),
    ("what's the deductible if I file a claim for my stolen phone on the protection plan", "equipment", "insurance_claim", ["KB-110", "KB-098"]),
    ("how much will you give me for my old galaxy s20", "equipment", "trade_in_return", ["KB-111"]),
    ("I don't like the phone I bought last week, I want to send it back", "equipment", "trade_in_return", ["KB-112"]),
    ("the tv app keeps saying my subscription isn't active even though it's in my plan", "digital_services", "streaming_tv", ["KB-113", "KB-114"]),
    ("please take the music streaming pack off my bill", "digital_services", "streaming_tv", ["KB-114"]),
    ("got a new phone, how do I get my photos back from the backup", "digital_services", "cloud_storage", ["KB-115", "KB-086"]),
    ("my cloud is full, how do I get more space", "digital_services", "cloud_storage", ["KB-115"]),
    ("the sim in my smart doorbell keeps going offline", "digital_services", "iot_smart_home", ["KB-116"]),
    ("my banking app closes as soon as I open it", "digital_services", "apps_issue", ["KB-117"]),
    ("how do I pay at the store by tapping my phone", "digital_services", "mobile_payments", ["KB-118"]),
    ("I want a vpn on my line to stay safe on public wifi", "digital_services", "security_services", ["KB-119"]),
    ("got a text saying I won a prize and need to click a link, is that really you?", "security_fraud", "spam_scam", ["KB-120"]),
    ("someone logged into my union mobile app and changed my email", "security_fraud", "account_compromised", ["KB-102", "KB-074"]),
    ("how do I stop apps from tracking where I am", "security_fraud", "privacy_concern", ["KB-072", "KB-117"]),
]
# New questions about topics absent from KB v1 (kb/source/not_covered.yaml), written by P4.
P_UNANSWERABLE_V1 = [
    ("we need a pbx phone system with 20 extensions for our office", "device_support", "call_features"),
    ("my phone wouldn't connect to 911 when I had a car accident", "call_quality", "cannot_call"),
    ("how do I turn on TTY for my deaf father's phone", "device_support", "settings"),
    ("the street lamp in front of my building has been broken for a week", "network_coverage", "outage"),
    ("will my identity theft insurance pay back the money the scammers took", "security_fraud", "account_compromised"),
    ("are you hiring at the store in the mall", "other", "off_topic"),
    ("how do I put all 50 of our company phones under device management", "account", "ownership"),
    ("the police want my location history, how do I get it for them", "security_fraud", "privacy_concern"),
    ("my landline at home has no dial tone", "call_quality", "cannot_call"),
    ("my electricity bill is way too high this month", "billing", "unexpected_charge"),
    ("where do I get an api key for your sms developer platform", "digital_services", "iot_smart_home"),
    ("how do I change the parental controls on my kid's game console", "digital_services", "security_services"),
]


# PII left after the automatic masking (found by manual review), replaced everywhere.
NAME_FIXES = [
    ("Good Allison,", "Good morning,"),
    ("Of course! Markus!", "Of course!"),
    ("transferred to you by Jaclyn", "transferred to you by a colleague"),
    ("last four digits are 1234", "last four digits are <PIN>"),
    ("Hi,mella, I'm", "Hi, I'm"),
    ("tell me how Jovan, the reason", "tell me the reason"),
    ("and Jaquelin told me", "and an agent told me"),
    ("Sorry to hear that you Georgianna.", "Sorry to hear that."),
]


def clean(text: str) -> str:
    for a, b in NAME_FIXES:
        text = text.replace(a, b)
    return text


def row(i: int, **kw) -> dict:
    kw["query"] = clean(kw["query"])
    kw["context"] = [{**c, "text": clean(c["text"])} for c in kw["context"]]
    return {"id": f"dev-{i:03d}", **kw}


def build(cands: list[dict], out: Path) -> list[dict]:
    """Return the dev rows and write them to ``out`` (JSONL).

    Row ids are sequential in the order below; new blocks are only appended, so old ids stay stable.
    A row is answerable iff its ``relevant_kb_ids`` is non-empty.
    """
    rows: list[dict] = []

    def add_corpus(block: dict) -> None:
        for idx, (intent, sub, rel) in block.items():
            c = cands[idx]
            q = c["query"]
            if idx in TEXT_FIXES:
                a, b = TEXT_FIXES[idx]
                assert a in q, (idx, q)
                q = q.replace(a, b)
            rows.append(row(len(rows) + 1, query=q, context=c["context"], intent=intent, sub_intent=sub,
                            relevant_kb_ids=rel, answerable=bool(rel), source="corpus",
                            conversation_id=c["conversation_id"], turn_idx=c["turn_idx"]))

    def add_paraphrases(items: list[tuple], source: str = "paraphrase") -> None:
        for q, ctx, intent, sub, rel in items:
            rows.append(row(len(rows) + 1, query=q, context=ctx, intent=intent, sub_intent=sub,
                            relevant_kb_ids=rel, answerable=bool(rel), source=source))

    add_corpus(CORPUS)                                                     # dev-001..144
    add_paraphrases([(q, [], i, s, r) for q, i, s, r in P])                # dev-145..233
    add_paraphrases(P_CTX, source="paraphrase_context")                    # dev-234..238
    add_corpus(CORPUS_NOT_IN_KB_V0)                                        # dev-239..251
    add_paraphrases([(q, [], i, s, r) for q, i, s, r in P_NOT_IN_KB_V0])   # dev-252..263
    add_corpus(CORPUS_V1)                                                  # taxonomy v1 additions
    add_paraphrases([(q, [], i, s, r) for q, i, s, r in P_V1])
    add_paraphrases([(q, [], i, s, []) for q, i, s in P_UNANSWERABLE_V1])

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), Counter((r["source"], r["answerable"]) for r in rows))
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build data/eval/retrieval_dev.jsonl")
    ap.add_argument("--candidates", default="data/interim/retrieval_candidates.jsonl")
    ap.add_argument("--out", default="data/eval/retrieval_dev.jsonl")
    args = ap.parse_args(argv)
    with resolve_path(args.candidates).open(encoding="utf-8") as f:
        cands = [json.loads(line) for line in f]
    build(cands, resolve_path(args.out))


if __name__ == "__main__":
    main()
