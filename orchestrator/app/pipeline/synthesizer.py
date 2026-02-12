"""Phase 3: Result synthesis using the primary (120b) model."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any

from app.clients.vllm_client import VLLMClient
from app.config import settings
from app.pipeline.prompts import SYNTHESIZE_SYSTEM
from app.pipeline.sub_agent import SubTaskResult

logger = logging.getLogger(__name__)


def _build_synthesis_prompt(
    messages: list[dict[str, str]],
    results: list[SubTaskResult],
) -> list[dict[str, str]]:
    """Assemble the synthesis messages: system + original convo + investigation results."""
    findings = []
    for r in results:
        status_note = ""
        if r.status != "success":
            status_note = f" [STATUS: {r.status}]"
        findings.append(
            f"### Sub-task {r.id}: {r.description}{status_note}\n{r.result or 'No result.'}"
        )

    investigation_block = (
        "Below are the results of parallel investigations:\n\n"
        + "\n\n".join(findings)
    )

    return [
        {"role": "system", "content": SYNTHESIZE_SYSTEM},
        *messages,
        {"role": "user", "content": investigation_block},
    ]


async def synthesize(
    client: VLLMClient,
    messages: list[dict[str, str]],
    results: list[SubTaskResult],
    stream: bool = False,
    request_params: dict[str, Any] | None = None,
) -> dict[str, Any] | AsyncIterator[bytes]:
    """
    Synthesize a final response from sub-task investigation results.
    Returns either a full response dict or an async iterator of SSE lines.
    """
    synth_messages = _build_synthesis_prompt(messages, results)
    params = request_params or {}

    payload: dict[str, Any] = {
        "model": settings.primary_model_name,
        "messages": synth_messages,
    }
    if params.get("temperature") is not None:
        payload["temperature"] = params["temperature"]
    if params.get("max_tokens") is not None:
        payload["max_tokens"] = params["max_tokens"]
    if params.get("top_p") is not None:
        payload["top_p"] = params["top_p"]
    if params.get("stop") is not None:
        payload["stop"] = params["stop"]

    if stream:
        return client.chat_completions_stream(
            payload, timeout=settings.synthesize_timeout
        )
    else:
        return await client.chat_completions(
            payload, timeout=settings.synthesize_timeout
        )
