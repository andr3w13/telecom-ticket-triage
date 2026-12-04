"""Routing: intent + urgency -> queue, priority, SLA. Owner: P3."""

from __future__ import annotations

from triage.schemas import Route
from triage.utils import load_config


class Router:
    def __init__(self, config: dict | None = None) -> None:
        self.config = config or load_config("routing")

    def route(self, intent: str, urgency: str) -> Route:
        queue = self.config["queues"].get(intent, "L1_general")
        prio = self.config["priority"].get(urgency, self.config["priority"]["medium"])
        return Route(queue=queue, priority=prio["priority"], sla_minutes=prio["sla_minutes"])
