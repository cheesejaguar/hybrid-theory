"""Phase 0: Quick complexity classification using the primary (120b) model."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from app.clients.vllm_client import VLLMClient
from app.config import settings
from app.pipeline.prompts import CLASSIFY_SYSTEM

logger = logging.getLogger(__name__)


@dataclass
class ClassifyResult:
    hybrid: bool
    reason: str


async def classify(
    client: VLLMClient,
    user_message: str,
) -> ClassifyResult:
    """
    Ask the 120b model whether the query warrants hybrid reasoning.
    Returns ClassifyResult; defaults to hybrid=True on any failure.
    """
    payload = {
        "model": settings.primary_model_name,
        "messages": [
            {"role": "system", "content": CLASSIFY_SYSTEM},
            {"role": "user", "content": user_message},
        ],
        "temperature": 0,
        "max_tokens": 64,
        "response_format": {"type": "json_object"},
    }

    try:
        resp = await client.chat_completions(payload, timeout=settings.classify_timeout)
        text = resp["choices"][0]["message"]["content"]
        data = json.loads(text)
        return ClassifyResult(
            hybrid=bool(data.get("hybrid", True)),
            reason=data.get("reason", ""),
        )
    except Exception:
        logger.warning("Classification failed, defaulting to hybrid=True", exc_info=True)
        return ClassifyResult(hybrid=True, reason="classification_failed")
