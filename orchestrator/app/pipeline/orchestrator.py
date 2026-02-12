"""Hybrid Reasoning Pipeline orchestrator — coordinates all phases."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from app.api.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    ChoiceMessage,
    HybridReasoningMetadata,
    SubTaskDetail,
    UsageInfo,
)
from app.api.streaming import rewrite_sse_stream
from app.clients.vllm_client import VLLMClient
from app.config import settings
from app.pipeline.classifier import classify
from app.pipeline.decomposer import decompose
from app.pipeline.sub_agent import investigate
from app.pipeline.synthesizer import synthesize

logger = logging.getLogger(__name__)


class HybridReasoningPipeline:
    """Coordinates classify → decompose → investigate → synthesize."""

    def __init__(self, primary_client: VLLMClient, subagent_client: VLLMClient):
        self.primary = primary_client
        self.subagent = subagent_client

    async def run(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse | AsyncIterator[str]:
        """
        Execute the full pipeline. Returns a response object (non-streaming)
        or an async iterator of SSE strings (streaming).
        """
        request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        messages = [m.model_dump() for m in request.messages]
        timing: dict[str, float] = {}

        # Extract last user message for context
        user_message = ""
        for m in reversed(messages):
            if m["role"] == "user":
                user_message = m["content"]
                break

        # ---- Phase 0: Classify ----
        use_hybrid: bool
        classify_reason = ""

        if request.hybrid_reasoning is not None:
            # Explicit override from caller
            use_hybrid = request.hybrid_reasoning
            classify_reason = "explicit_override"
        else:
            t0 = time.monotonic()
            result = await classify(self.primary, user_message)
            timing["classify"] = round(time.monotonic() - t0, 3)
            use_hybrid = result.hybrid
            classify_reason = result.reason

        # ---- Bypass mode: direct passthrough to 120b ----
        if not use_hybrid:
            return await self._bypass(
                request, messages, request_id, classify_reason, timing
            )

        # ---- Phase 1: Decompose ----
        t0 = time.monotonic()
        decomposition = await decompose(self.primary, messages)
        timing["decompose"] = round(time.monotonic() - t0, 3)
        logger.info(
            "Decomposed into %d sub-tasks: %s",
            len(decomposition.sub_tasks),
            [t.description[:60] for t in decomposition.sub_tasks],
        )

        # ---- Phase 2: Investigate ----
        t0 = time.monotonic()
        results = await investigate(self.subagent, decomposition.sub_tasks, user_message)
        timing["investigate"] = round(time.monotonic() - t0, 3)
        succeeded = sum(1 for r in results if r.status == "success")
        logger.info("Investigation complete: %d/%d succeeded", succeeded, len(results))

        # ---- Phase 3: Synthesize ----
        request_params = {
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "top_p": request.top_p,
            "stop": request.stop,
        }

        if request.stream:
            t0 = time.monotonic()
            raw_stream = await synthesize(
                self.primary, messages, results, stream=True, request_params=request_params
            )
            # Return rewritten SSE stream
            return rewrite_sse_stream(raw_stream, model="hybrid", chunk_id=request_id)
        else:
            t0 = time.monotonic()
            synth_resp = await synthesize(
                self.primary, messages, results, stream=False, request_params=request_params
            )
            timing["synthesize"] = round(time.monotonic() - t0, 3)

            content = synth_resp["choices"][0]["message"]["content"]
            usage_data = synth_resp.get("usage", {})

            # Build reasoning metadata
            reasoning_meta = None
            if request.include_reasoning:
                reasoning_meta = HybridReasoningMetadata(
                    mode="hybrid",
                    classify_reason=classify_reason,
                    sub_tasks=[
                        SubTaskDetail(
                            id=r.id,
                            description=r.description,
                            status=r.status,
                            result=r.result,
                        )
                        for r in results
                    ],
                    timing=timing,
                )

            return ChatCompletionResponse(
                id=request_id,
                model="hybrid",
                choices=[
                    Choice(message=ChoiceMessage(content=content)),
                ],
                usage=UsageInfo(**usage_data) if usage_data else UsageInfo(),
                hybrid_reasoning=reasoning_meta,
            )

    async def _bypass(
        self,
        request: ChatCompletionRequest,
        messages: list[dict[str, str]],
        request_id: str,
        classify_reason: str,
        timing: dict[str, float],
    ) -> ChatCompletionResponse | AsyncIterator[str]:
        """Direct passthrough to the 120b model (bypass hybrid pipeline)."""
        payload: dict[str, Any] = {
            "model": settings.primary_model_name,
            "messages": messages,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.stop is not None:
            payload["stop"] = request.stop

        if request.stream:
            raw_stream = self.primary.chat_completions_stream(payload)
            return rewrite_sse_stream(raw_stream, model="hybrid", chunk_id=request_id)
        else:
            t0 = time.monotonic()
            resp = await self.primary.chat_completions(payload)
            timing["bypass"] = round(time.monotonic() - t0, 3)

            content = resp["choices"][0]["message"]["content"]
            usage_data = resp.get("usage", {})

            reasoning_meta = None
            if request.include_reasoning:
                reasoning_meta = HybridReasoningMetadata(
                    mode="bypass",
                    classify_reason=classify_reason,
                    timing=timing,
                )

            return ChatCompletionResponse(
                id=request_id,
                model="hybrid",
                choices=[
                    Choice(message=ChoiceMessage(content=content)),
                ],
                usage=UsageInfo(**usage_data) if usage_data else UsageInfo(),
                hybrid_reasoning=reasoning_meta,
            )
