"""FastAPI app. Owner: P5.

Run:  uvicorn triage.api.main:app --reload
Docs: http://127.0.0.1:8000/docs

Errors always have the shape ``{"error": {"code": "...", "message": "..."}}``:

* 422 ``empty_message`` / ``no_text_content`` / ``non_english`` / ``invalid_context`` / ``invalid_request``
* 413 ``message_too_long`` / ``context_too_long``
* 503 ``pipeline_unavailable`` -- models could not be loaded
* 500 ``internal_error``

If the LLM is unavailable the request still succeeds: the result contains the
classification, route and articles, and ``draft.refused = true`` with
``refusal_reason = "llm_unavailable: ..."`` (handled in triage.generation).
"""

from __future__ import annotations

import logging
from functools import lru_cache

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from triage.api.validation import InputError, validate_context, validate_text
from triage.pipeline import TriagePipeline
from triage.schemas import TriageResult, Turn
from triage.utils import load_config

logger = logging.getLogger(__name__)


class PipelineUnavailable(RuntimeError):
    """The triage pipeline could not be created (missing models, configs...)."""


@lru_cache(maxsize=1)
def _api_limits() -> dict:
    try:
        return load_config("generation").get("api", {}) or {}
    except FileNotFoundError:
        return {}


@lru_cache(maxsize=1)
def _create_pipeline() -> TriagePipeline:
    return TriagePipeline()


def get_pipeline() -> TriagePipeline:
    """FastAPI dependency. Created lazily so that the app starts even if models are missing."""
    try:
        return _create_pipeline()
    except Exception as e:  # noqa: BLE001
        logger.exception("Pipeline initialization failed")
        raise PipelineUnavailable(str(e)) from e


def _create_app() -> FastAPI:
    kwargs = {"title": "Telecom Ticket Triage", "version": "0.1.0"}
    try:
        # Recent FastAPI ships native OpenTelemetry; its "logs" signal crashes with
        # some opentelemetry-api versions (get_logger() signature change). We do not need it.
        return FastAPI(**kwargs, telemetry={"logs": False})
    except TypeError:  # older FastAPI without the telemetry argument
        return FastAPI(**kwargs)


app = _create_app()


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


@app.exception_handler(InputError)
async def _input_error(_: Request, exc: InputError) -> JSONResponse:
    return _error(exc.status_code, exc.code, exc.message)


@app.exception_handler(RequestValidationError)
async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    first = exc.errors()[0] if exc.errors() else {}
    where = ".".join(str(p) for p in first.get("loc", []))
    return _error(422, "invalid_request", f"{where}: {first.get('msg', 'invalid request')}")


@app.exception_handler(PipelineUnavailable)
async def _pipeline_unavailable(_: Request, exc: PipelineUnavailable) -> JSONResponse:
    return _error(503, "pipeline_unavailable", f"Pipeline is not available: {exc}")


@app.exception_handler(Exception)
async def _internal_error(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error")
    return _error(500, "internal_error", f"{type(exc).__name__}: {exc}")


class TriageRequest(BaseModel):
    text: str = Field(..., description="Current customer message (English).")
    context: list[Turn] = Field(default_factory=list, description="Previous turns, oldest first.")

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "text": "My internet has been very slow since Monday on my iPhone 13",
                "context": [{"speaker": "agent", "text": "How can I help you today?"}],
            }]
        }
    }


@app.get("/health")
def health() -> dict:
    from triage.generation.llm import resolve_llm_config

    llm = resolve_llm_config(load_config("llm"))
    return {"status": "ok", "llm_backend": llm.get("backend"), "llm_model": llm.get("model_id")}


@app.post("/triage", response_model=TriageResult)
def triage(req: TriageRequest, pipeline: TriagePipeline = Depends(get_pipeline)) -> TriageResult:
    limits = _api_limits()
    text = validate_text(req.text, limits)
    context = validate_context([t.model_dump() for t in req.context], limits)
    try:
        return pipeline.run(text, context)
    except ValueError as e:  # pipeline-level input rejection
        raise InputError("invalid_input", str(e)) from e
