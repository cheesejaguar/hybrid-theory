"""SSE streaming helpers for OpenAI-compatible chat completion chunks."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any


def make_chunk(
    content: str | None = None,
    role: str | None = None,
    finish_reason: str | None = None,
    model: str = "hybrid",
    chunk_id: str | None = None,
) -> str:
    """Build a single SSE data line from chunk parameters."""
    chunk_id = chunk_id or f"chatcmpl-{uuid.uuid4().hex[:12]}"
    delta: dict[str, Any] = {}
    if role is not None:
        delta["role"] = role
    if content is not None:
        delta["content"] = content

    payload = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(payload)}\n\n"


async def rewrite_sse_stream(
    raw_lines: AsyncIterator[bytes],
    model: str = "hybrid",
    chunk_id: str | None = None,
) -> AsyncIterator[str]:
    """
    Consume raw SSE lines from a vLLM backend, rewrite the model name
    and request id, then yield OpenAI-format SSE strings.
    """
    chunk_id = chunk_id or f"chatcmpl-{uuid.uuid4().hex[:12]}"

    async for raw in raw_lines:
        line = raw.decode() if isinstance(raw, bytes) else raw
        if not line.startswith("data: "):
            continue
        data = line[len("data: "):]
        if data.strip() == "[DONE]":
            yield "data: [DONE]\n\n"
            return

        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue

        obj["model"] = model
        obj["id"] = chunk_id
        yield f"data: {json.dumps(obj)}\n\n"

    yield "data: [DONE]\n\n"
