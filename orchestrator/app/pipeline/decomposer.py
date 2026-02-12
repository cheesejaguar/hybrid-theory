"""Phase 1: Prompt decomposition into independent sub-tasks using 120b."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from app.clients.vllm_client import VLLMClient
from app.config import settings
from app.pipeline.prompts import DECOMPOSE_SYSTEM

logger = logging.getLogger(__name__)


@dataclass
class SubTask:
    id: str
    description: str


@dataclass
class DecompositionResult:
    sub_tasks: list[SubTask] = field(default_factory=list)


async def decompose(
    client: VLLMClient,
    messages: list[dict[str, str]],
) -> DecompositionResult:
    """
    Ask the 120b model to decompose the conversation into sub-tasks.
    Falls back to a single sub-task containing the last user message on failure.
    """
    payload = {
        "model": settings.primary_model_name,
        "messages": [
            {"role": "system", "content": DECOMPOSE_SYSTEM},
            *messages,
        ],
        "temperature": 0.3,
        "max_tokens": 1024,
        "response_format": {"type": "json_object"},
    }

    last_user_msg = ""
    for m in reversed(messages):
        if m["role"] == "user":
            last_user_msg = m["content"]
            break

    try:
        resp = await client.chat_completions(payload, timeout=settings.decompose_timeout)
        text = resp["choices"][0]["message"]["content"]
        data = json.loads(text)

        raw_tasks = data.get("sub_tasks", [])
        if not raw_tasks:
            raise ValueError("Empty sub_tasks array")

        sub_tasks = [
            SubTask(id=str(t.get("id", i + 1)), description=t["description"])
            for i, t in enumerate(raw_tasks)
        ]

        # Enforce max_sub_tasks limit
        return DecompositionResult(sub_tasks=sub_tasks[: settings.max_sub_tasks])

    except Exception:
        logger.warning("Decomposition failed, falling back to single task", exc_info=True)
        return DecompositionResult(
            sub_tasks=[SubTask(id="1", description=last_user_msg or "Answer the query.")]
        )
