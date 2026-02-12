"""FastAPI application entrypoint with lifespan management."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.router import router
from app.clients.vllm_client import VLLMClient
from app.config import settings
from app.pipeline.orchestrator import HybridReasoningPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---- Startup ----
    logger.info("Starting Hybrid Theory orchestrator")
    logger.info("Primary backend: %s", settings.primary_model_url)
    logger.info("Sub-agent backend: %s", settings.subagent_model_url)

    primary_client = VLLMClient(
        base_url=settings.primary_model_url,
        pool_size=settings.primary_pool_size,
    )
    subagent_client = VLLMClient(
        base_url=settings.subagent_model_url,
        pool_size=settings.subagent_pool_size,
    )

    # Wait for backends to be ready
    logger.info("Waiting for vLLM backends...")
    await primary_client.wait_until_ready(
        timeout=settings.backend_ready_timeout,
        interval=settings.backend_ready_interval,
    )
    await subagent_client.wait_until_ready(
        timeout=settings.backend_ready_timeout,
        interval=settings.backend_ready_interval,
    )
    logger.info("All backends ready")

    # Wire up pipeline
    pipeline = HybridReasoningPipeline(primary_client, subagent_client)

    app.state.primary_client = primary_client
    app.state.subagent_client = subagent_client
    app.state.pipeline = pipeline

    yield

    # ---- Shutdown ----
    logger.info("Shutting down orchestrator")
    await primary_client.close()
    await subagent_client.close()


app = FastAPI(
    title="Hybrid Theory",
    description="Multi-agent hybrid reasoning LLM server",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)
