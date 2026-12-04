"""FastAPI app. Run: uvicorn triage.api.main:app --reload. Owner: P5."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from triage.pipeline import TriagePipeline
from triage.schemas import TriageResult, Turn

MAX_LEN = 4000

app = FastAPI(title="Telecom Ticket Triage")
pipeline = TriagePipeline()


class TriageRequest(BaseModel):
    text: str
    context: list[Turn] = Field(default_factory=list)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/triage", response_model=TriageResult)
def triage(req: TriageRequest) -> TriageResult:
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="Empty message")
    if len(req.text) > MAX_LEN:
        raise HTTPException(status_code=422, detail=f"Message longer than {MAX_LEN} chars")
    return pipeline.run(req.text, [t.model_dump() for t in req.context])
