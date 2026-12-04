"""Sentiment and urgency classification (+ rule-based urgency signals). Owner: P3.

Public API: ``AttributesPredictor.load(cfg).predict(text, context=None)``.
"""

from triage.attributes.predictor import AttributesPredictor

__all__ = ["AttributesPredictor"]
