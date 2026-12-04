"""Routing: intent + urgency (+ sentiment) -> queue, priority, SLA. Owner: P3.

Rules (all in ``configs/routing.yaml``), applied in this order:

1. ``min_urgency_by_intent`` — floor for some intents
   (e.g. ``lost_stolen`` is always at least ``critical``);
2. queue from ``queues[intent]`` (unknown intent -> ``default_queue``);
3. ``critical_to_l2`` — critical tickets go to the L2 version of the queue
   (``L1_network`` -> ``L2_network``);
4. ``negative_bump`` — negative sentiment at listed urgencies raises the
   *priority/SLA* by one level (the queue does not change);
5. priority and SLA from ``priority[level]``.

``route(intent, urgency)`` keeps the original signature; ``sentiment`` and
``sentiment_confidence`` are optional keyword arguments.
"""

from __future__ import annotations

from triage.schemas import Route
from triage.utils import load_config

DEFAULT_LEVELS = ["low", "medium", "high", "critical"]


class Router:
    def __init__(self, config: dict | None = None) -> None:
        self.config = config or load_config("routing")
        self.levels: list[str] = self.config.get("levels", DEFAULT_LEVELS)
        self.escalation: dict = self.config.get("escalation") or {}

    # ------------------------------------------------------------------ helpers
    def _idx(self, level: str) -> int:
        return self.levels.index(level) if level in self.levels else self.levels.index("medium")

    def adjust_urgency(self, intent: str, urgency: str) -> str:
        """Apply the per-intent urgency floor (``min_urgency_by_intent``).

        Unknown urgency labels are treated as ``medium``.
        """
        level = urgency if urgency in self.levels else "medium"
        floor = (self.escalation.get("min_urgency_by_intent") or {}).get(intent)
        if floor and self._idx(floor) > self._idx(level):
            return floor
        return level

    # ------------------------------------------------------------------ main API
    def route_with_reasons(
        self,
        intent: str,
        urgency: str,
        sentiment: str | None = None,
        sentiment_confidence: float | None = None,
    ) -> tuple[Route, list[str]]:
        """Route a ticket and return human-readable reasons for every escalation."""
        reasons: list[str] = []
        level = self.adjust_urgency(intent, urgency)
        if level != urgency:
            reasons.append(f"urgency {urgency} -> {level} for intent {intent}")

        queue = self.config["queues"].get(intent, self.config.get("default_queue", "L1_general"))
        if self.escalation.get("critical_to_l2", False) and level == "critical" and queue.startswith("L1_"):
            queue = "L2_" + queue[3:]
            reasons.append("critical urgency -> L2 queue")

        prio_level = level
        bump = self.escalation.get("negative_bump") or {}
        if (
            bump.get("enabled", False)
            and sentiment == "negative"
            and level in bump.get("urgencies", [])
            and (sentiment_confidence is None
                 or sentiment_confidence >= float(bump.get("min_confidence", 0.0)))
        ):
            prio_level = self.levels[min(self._idx(level) + 1, len(self.levels) - 1)]
            reasons.append(f"negative sentiment -> priority of {prio_level}")

        prio = self.config["priority"].get(prio_level, self.config["priority"]["medium"])
        return Route(queue=queue, priority=prio["priority"], sla_minutes=prio["sla_minutes"]), reasons

    def route(
        self,
        intent: str,
        urgency: str,
        sentiment: str | None = None,
        sentiment_confidence: float | None = None,
    ) -> Route:
        return self.route_with_reasons(intent, urgency, sentiment, sentiment_confidence)[0]
