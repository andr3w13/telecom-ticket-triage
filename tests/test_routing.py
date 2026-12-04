import pytest

from triage.routing import Router
from triage.utils import load_config


@pytest.fixture(scope="module")
def router():
    return Router()


def test_backward_compatible_signature(router):
    r = router.route("mobile_data", "medium")
    assert (r.queue, r.priority, r.sla_minutes) == ("L1_data", "P3", 240)


def test_all_taxonomy_intents_have_queue(router):
    taxonomy = load_config("taxonomy")
    for intent in taxonomy["intents"]:
        assert intent in router.config["queues"], intent


def test_unknown_intent_and_urgency(router):
    r = router.route("something_new", "weird")
    assert r.queue == "L1_general" and r.priority == "P3"


def test_lost_stolen_is_always_critical(router):
    r, reasons = router.route_with_reasons("lost_stolen", "low")
    assert (r.queue, r.priority, r.sla_minutes) == ("L2_security", "P1", 15)
    assert reasons


def test_critical_goes_to_l2(router):
    r = router.route("network_coverage", "critical")
    assert (r.queue, r.priority) == ("L2_network", "P1")


def test_negative_high_bumps_priority_not_queue(router):
    base = router.route("billing", "high")
    bumped = router.route("billing", "high", sentiment="negative", sentiment_confidence=0.95)
    assert base.priority == "P2" and bumped.priority == "P1"
    assert bumped.sla_minutes == 15 and bumped.queue == base.queue == "L1_billing"


def test_negative_bump_needs_confidence_and_level(router):
    assert router.route("billing", "high", sentiment="negative", sentiment_confidence=0.5).priority == "P2"
    assert router.route("billing", "medium", sentiment="negative", sentiment_confidence=0.99).priority == "P3"
    assert router.route("billing", "high", sentiment="positive", sentiment_confidence=0.99).priority == "P2"


def test_escalation_can_be_disabled():
    cfg = load_config("routing")
    cfg["escalation"] = {}
    r = Router(cfg)
    assert r.route("network_coverage", "critical").queue == "L1_network"
    assert r.route("lost_stolen", "low").priority == "P4"
