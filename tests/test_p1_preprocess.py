import pytest

from triage.data.prelabel import prelabel, prelabel_intent
from triage.data.preprocess import mask_pii, normalize_text, preprocess, turn_category


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Sure, my account PIN is 1234.", "Sure, my account PIN is <PIN>."),
        ("Sure, it's 1234.", "Sure, it's <PIN>."),
        ("my phone number is 555-555-1234", "my phone number is <PHONE>"),
        ("call me at 555-1234 please", "call me at <PHONE> please"),
        ("Sure, my account number is 1234567890.", "Sure, my account number is <ID>."),
        ("The order number is #423456.", "The order number is <ID>."),
        ("card XXXX-XXXX-XXXX-1234", "card <CARD>"),
        ("my email is [a.b@email.com](mailto:a.b@email.com).", "my email is <EMAIL>."),
        ("My name is Anita Smith, and", "My name is <NAME>, and"),
        ("I live at 123 Main Street, Apt 101.", "I live at <ADDRESS>."),
        ("the last four digits of my SSN are 5678.", "the last four digits of my SSN are <PIN>."),
    ],
)
def test_mask_pii(raw, expected):
    assert mask_pii(raw) == expected


@pytest.mark.parametrize(
    "text",
    ["I was charged $45.99 extra", "the 10GB plan with 1000 minutes", "It's 10,000 mAh", "In 2023 I paid $1,200.50",
     "I have an iPhone 12 Pro and a Galaxy S21"],
)
def test_mask_pii_keeps_amounts_and_models(text):
    assert mask_pii(text) == text


def test_normalize_text():
    assert normalize_text("  Hi \n\n there’s  a\tproblem ") == "Hi there's a problem"
    assert normalize_text("") == ""


@pytest.mark.parametrize(
    "text, category",
    [
        ("Hi, I'm having trouble with my mobile hotspot, it keeps disconnecting.", "informative"),
        ("I'm going to Japan next week and need an international data plan.", "informative"),
        ("Sure, my account PIN is 1234.", "identification"),
        ("Sure, my name is John Smith and my account number is 1234567890.", "identification"),
        ("No, that's all for now. Thanks again!", "courtesy"),
        ("Thanks, you too. Bye.", "courtesy"),
        ("Yes, please.", "too_short"),
        ("Yes, I've tried that already and it didn't help.", "filler"),
        ("(hangs up)", "stage_direction"),
    ],
)
def test_turn_category(text, category):
    assert turn_category(preprocess(text)) == category


@pytest.mark.parametrize(
    "text, intent",
    [
        ("My phone was stolen last night", "lost_stolen"),
        ("I'm getting a lot of spam calls", "security_fraud"),
        ("I need to activate roaming for my trip to Spain", "roaming"),
        ("My bill is higher than usual this month", "billing"),
        ("I want to set up autopay", "payment"),
        ("My calls keep dropping", "call_quality"),
        ("my internet speed is really slow", "mobile_data"),
        ("I can't get any signal at home", "network_coverage"),
        ("My screen is cracked and I need a repair", "equipment"),
        ("My cloud backup keeps failing", "digital_services"),
        ("How do I set up voicemail?", "device_support"),
        ("I'd like to cancel my service", "account"),
        ("Can you tell me about your family plans?", "plan_change"),
    ],
)
def test_prelabel(text, intent):
    assert prelabel_intent(text) == intent


def test_prelabel_none():
    assert prelabel("I will wait for that then, no worries at all") is None
    assert prelabel_intent("zzz", default="unknown") == "unknown"
