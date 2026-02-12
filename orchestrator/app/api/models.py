"""OpenAI-compatible Pydantic models for the chat completions API."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field


# ------------------------------------------------------------------
# Request models
# ------------------------------------------------------------------


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "hybrid"
    messages: list[ChatMessage]
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    stream: bool = False
    stop: str | list[str] | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    n: int = 1

    # Hybrid-theory extensions
    hybrid_reasoning: bool | None = None  # None = auto-detect
    include_reasoning: bool = False


# ------------------------------------------------------------------
# Response models (non-streaming)
# ------------------------------------------------------------------


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChoiceMessage(BaseModel):
    role: str = "assistant"
    content: str


class Choice(BaseModel):
    index: int = 0
    message: ChoiceMessage
    finish_reason: str | None = "stop"


class SubTaskDetail(BaseModel):
    id: str
    description: str
    status: str
    result: str | None = None


class HybridReasoningMetadata(BaseModel):
    mode: str  # "hybrid" or "bypass"
    classify_reason: str | None = None
    sub_tasks: list[SubTaskDetail] = []
    timing: dict[str, float] = {}


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:12]}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = "hybrid"
    choices: list[Choice]
    usage: UsageInfo = Field(default_factory=UsageInfo)
    hybrid_reasoning: HybridReasoningMetadata | None = None


# ------------------------------------------------------------------
# Streaming models
# ------------------------------------------------------------------


class DeltaMessage(BaseModel):
    role: str | None = None
    content: str | None = None


class ChunkChoice(BaseModel):
    index: int = 0
    delta: DeltaMessage
    finish_reason: str | None = None


class ChatCompletionChunk(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:12]}")
    object: str = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = "hybrid"
    choices: list[ChunkChoice]


# ------------------------------------------------------------------
# Model listing
# ------------------------------------------------------------------


class ModelObject(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "hybrid-theory"


class ModelListResponse(BaseModel):
    object: str = "list"
    data: list[ModelObject]


# ------------------------------------------------------------------
# Errors
# ------------------------------------------------------------------


class ErrorDetail(BaseModel):
    message: str
    type: str = "server_error"
    code: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
