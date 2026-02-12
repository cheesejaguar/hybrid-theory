"""Phase 2: Concurrent sub-task investigation using the 20b sub-agent model."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from app.clients.vllm_client import VLLMClient
from app.config import settings
from app.pipeline.decomposer import SubTask
from app.pipeline.prompts import SUB_AGENT_SYSTEM

logger = logging.getLogger(__name__)


@dataclass
class SubTaskResult:
    id: str
    description: str
    status: str  # "success" | "failed" | "timeout"
    result: str | None = None


async def _investigate_one(
    client: VLLMClient,
    task: SubTask,
    semaphore: asyncio.Semaphore,
    original_context: str,
) -> SubTaskResult:
    """Run a single sub-task against the 20b model."""
    async with semaphore:
        payload = {
            "model": settings.subagent_model_name,
            "messages": [
                {"role": "system", "content": SUB_AGENT_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Original query context: {original_context}\n\n"
                        f"Your assigned sub-task: {task.description}"
                    ),
                },
            ],
            "temperature": 0.4,
            "max_tokens": 2048,
        }

        try:
            resp = await asyncio.wait_for(
                client.chat_completions(payload, timeout=settings.sub_task_timeout),
                timeout=settings.sub_task_timeout,
            )
            content = resp["choices"][0]["message"]["content"]
            return SubTaskResult(
                id=task.id,
                description=task.description,
                status="success",
                result=content,
            )
        except asyncio.TimeoutError:
            logger.warning("Sub-task %s timed out", task.id)
            return SubTaskResult(
                id=task.id,
                description=task.description,
                status="timeout",
            )
        except Exception:
            logger.warning("Sub-task %s failed", task.id, exc_info=True)
            return SubTaskResult(
                id=task.id,
                description=task.description,
                status="failed",
            )


async def investigate(
    client: VLLMClient,
    sub_tasks: list[SubTask],
    original_context: str,
) -> list[SubTaskResult]:
    """
    Dispatch all sub-tasks concurrently to the 20b model.
    Bounded by a semaphore matching max_sub_tasks.
    """
    semaphore = asyncio.Semaphore(settings.max_sub_tasks)
    coros = [
        _investigate_one(client, task, semaphore, original_context)
        for task in sub_tasks
    ]
    return list(await asyncio.gather(*coros))
