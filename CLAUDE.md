# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

Multi-agent LLM serving system for NVIDIA DGX Spark (GB10, 128 GiB unified memory). A FastAPI orchestrator coordinates two vLLM backends — a 120b primary model and a 20b sub-agent — through a four-phase pipeline: classify → decompose → investigate (concurrent) → synthesize. Simple queries bypass the pipeline and go directly to the 120b model.

## Running the Stack

```bash
# Start all services (sequential: 120b loads first, then 20b, then orchestrator)
docker compose up -d

# Watch startup progress (120b takes ~2min, 20b ~1min after)
docker compose logs -f

# Smoke test (run after all healthchecks pass)
bash scripts/smoke-test.sh

# Run benchmarks (requires stack to be running)
python3 scripts/benchmark.py --orchestrator http://localhost:8000 --judge http://localhost:8001/v1
python3 scripts/benchmark.py --resume  # skip completed benchmark suites

# Generate result charts from benchmark JSON
python3 scripts/generate_charts.py
```

There are no unit tests or linting configured. The orchestrator has no dev/local mode — it requires the vLLM backends to be running.

## Architecture

Three Docker services on a bridge network (`hybrid-net`):

- **vllm-primary** (`:8001`) — gpt-oss-120b, 0.62 GPU mem (~75 GiB), max 4 seqs, 8192 ctx
- **vllm-subagent** (`:8002`) — gpt-oss-20b, 0.25 GPU mem (~25 GiB), max 8 seqs, 4096 ctx
- **orchestrator** (`:8000`) — FastAPI app, OpenAI-compatible API

Startup order is enforced via `depends_on` + healthchecks: primary must be healthy before subagent starts (critical for memory allocation on unified memory).

### Pipeline Flow (`orchestrator/app/pipeline/`)

1. **classifier.py** — 120b classifies query complexity → JSON `{hybrid: bool}`. Temp 0, 64 max tokens, JSON mode. Defaults to hybrid=true on failure.
2. **decomposer.py** — 120b breaks query into 1–6 independent sub-tasks as structured JSON. Temp 0.3.
3. **sub_agent.py** — Sub-tasks dispatched concurrently to 20b via `asyncio.gather` + semaphore (max 6). Temp 0.4, 2048 tokens, 30s timeout per task.
4. **synthesizer.py** — 120b combines original conversation + all sub-task results into a unified response. Supports streaming.

The caller can override classification with `hybrid_reasoning: true/false` in the request body. Setting `include_reasoning: true` returns pipeline metadata (timing, sub-task details) in the response.

### Key Implementation Details

- **VLLMClient** (`clients/vllm_client.py`) — Async httpx client with connection pooling, streaming via `aiter_lines`, and startup polling (`wait_until_ready`).
- **SSE rewriting** (`api/streaming.py`) — Backend SSE streams are rewritten to use model name "hybrid" and a consistent request ID.
- **Config** (`config.py`) — All settings via pydantic-settings, loaded from `.env`. Timeouts, pool sizes, model URLs/names are all configurable.
- **API models** (`api/models.py`) — OpenAI-compatible request/response Pydantic models with `hybrid_reasoning` and `include_reasoning` extensions.

## Hardware Constraints (DGX Spark / GB10)

- Must use `VLLM_ATTENTION_BACKEND=TORCH_SDPA` — FlashInfer lacks attention sinks support needed by 120b's interleaved sliding-window attention (window=128). FlashAttention lacks FA3 for Blackwell (compute 12.1).
- `ipc: host` required for vLLM containers on GB10.
- Both models use MXFP4 quantization with bf16 KV cache (fp8 KV not supported on GB10).

## Build Notes

The orchestrator uses hatch as build backend. The Dockerfile must copy `app/` before `pip install .` because hatch needs the package directory present at build time. The `pyproject.toml` must include `[tool.hatch.build.targets.wheel] packages = ["app"]`.
