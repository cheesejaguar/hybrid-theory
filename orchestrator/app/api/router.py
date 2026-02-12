"""API router: OpenAI-compatible endpoints."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.api.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ErrorDetail,
    ErrorResponse,
    ModelListResponse,
    ModelObject,
)
from app.pipeline.orchestrator import HybridReasoningPipeline

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_pipeline(request: Request) -> HybridReasoningPipeline:
    return request.app.state.pipeline


# ------------------------------------------------------------------
# POST /v1/chat/completions
# ------------------------------------------------------------------


@router.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest, request: Request):
    pipeline = _get_pipeline(request)

    try:
        result = await pipeline.run(body)
    except Exception:
        logger.exception("Pipeline error")
        err = ErrorResponse(error=ErrorDetail(message="Internal pipeline error"))
        return JSONResponse(status_code=500, content=err.model_dump())

    if isinstance(result, ChatCompletionResponse):
        data = result.model_dump(exclude_none=True)
        if not body.include_reasoning:
            data.pop("hybrid_reasoning", None)
        return JSONResponse(content=data)
    else:
        # Streaming async iterator
        return StreamingResponse(
            result,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )


# ------------------------------------------------------------------
# GET /v1/models
# ------------------------------------------------------------------


@router.get("/v1/models")
async def list_models():
    resp = ModelListResponse(
        data=[
            ModelObject(id="hybrid", owned_by="hybrid-theory"),
            ModelObject(id="gpt-oss-120b", owned_by="openai"),
            ModelObject(id="gpt-oss-20b", owned_by="openai"),
        ]
    )
    return JSONResponse(content=resp.model_dump())


# ------------------------------------------------------------------
# GET /health
# ------------------------------------------------------------------


@router.get("/health")
async def health(request: Request):
    primary = request.app.state.primary_client
    subagent = request.app.state.subagent_client

    status = {"orchestrator": "ok", "primary": "unknown", "subagent": "unknown"}
    try:
        await primary.list_models()
        status["primary"] = "ok"
    except Exception:
        status["primary"] = "error"

    try:
        await subagent.list_models()
        status["subagent"] = "ok"
    except Exception:
        status["subagent"] = "error"

    all_ok = all(v == "ok" for v in status.values())
    return JSONResponse(
        status_code=200 if all_ok else 503,
        content=status,
    )
