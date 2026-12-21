"""Data contracts shared by all modules: labeled example, KB article, TriageResult."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Turn(BaseModel):
    speaker: str
    text: str


class Entity(BaseModel):
    label: str
    text: str
    start: int
    end: int


class LabeledExample(BaseModel):
    id: str
    conversation_id: str
    turn_idx: int
    context: list[Turn] = Field(default_factory=list)
    text: str
    intent: str
    sub_intent: str
    sentiment: str
    urgency: str
    entities: list[Entity] = Field(default_factory=list)
    label_source: str  # "llm" | "human"
    split: str  # "train" | "val" | "test"


class KBArticle(BaseModel):
    kb_id: str
    title: str
    intent: str
    sub_intents: list[str] = Field(default_factory=list)
    symptoms: list[str] = Field(default_factory=list)
    steps: list[str] = Field(default_factory=list)
    preconditions: str = ""
    escalation: str = ""
    source: str = "synthetic"


class Prediction(BaseModel):
    label: str
    confidence: float


class Route(BaseModel):
    queue: str
    priority: str
    sla_minutes: int


class ArticleHit(BaseModel):
    kb_id: str
    title: str
    score: float


class Draft(BaseModel):
    text: str = ""
    citations: list[str] = Field(default_factory=list)
    grounded: bool = False
    unsupported_sentences: list[str] = Field(default_factory=list)
    refused: bool = False
    refusal_reason: str | None = None


class TriageResult(BaseModel):
    intent: Prediction
    sub_intent: Prediction
    sentiment: Prediction
    urgency: Prediction
    entities: list[Entity] = Field(default_factory=list)
    route: Route
    articles: list[ArticleHit] = Field(default_factory=list)
    draft: Draft
    latency_ms: dict[str, float] = Field(default_factory=dict)
