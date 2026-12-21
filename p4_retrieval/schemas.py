from pydantic import BaseModel, Field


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
