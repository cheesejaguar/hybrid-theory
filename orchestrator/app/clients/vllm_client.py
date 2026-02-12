from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class VLLMClient:
    """Async HTTP client for a vLLM OpenAI-compatible backend."""

    def __init__(self, base_url: str, pool_size: int = 10, default_timeout: float = 60):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(default_timeout, connect=10),
            limits=httpx.Limits(
                max_connections=pool_size,
                max_keepalive_connections=pool_size,
            ),
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def close(self) -> None:
        await self._client.aclose()

    async def wait_until_ready(self, timeout: float = 600, interval: float = 5) -> None:
        """Poll /models until the backend responds."""
        deadline = asyncio.get_event_loop().time() + timeout
        while asyncio.get_event_loop().time() < deadline:
            try:
                resp = await self._client.get("/models", timeout=5)
                if resp.status_code == 200:
                    logger.info("Backend ready: %s", self.base_url)
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(interval)
        raise TimeoutError(f"Backend not ready after {timeout}s: {self.base_url}")

    # ------------------------------------------------------------------
    # Chat completions
    # ------------------------------------------------------------------

    async def chat_completions(
        self,
        payload: dict[str, Any],
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Non-streaming chat completion request."""
        payload = {**payload, "stream": False}
        resp = await self._client.post(
            "/chat/completions",
            json=payload,
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()

    async def chat_completions_stream(
        self,
        payload: dict[str, Any],
        timeout: float | None = None,
    ) -> AsyncIterator[bytes]:
        """Streaming chat completion — yields raw SSE lines."""
        payload = {**payload, "stream": True}
        async with self._client.stream(
            "POST",
            "/chat/completions",
            json=payload,
            timeout=timeout,
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line:
                    yield line.encode()

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------

    async def list_models(self) -> dict[str, Any]:
        resp = await self._client.get("/models", timeout=10)
        resp.raise_for_status()
        return resp.json()
