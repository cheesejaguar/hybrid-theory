#!/usr/bin/env bash
# Healthcheck script for vLLM containers.
# Usage: healthcheck.sh <port>
set -euo pipefail

PORT="${1:-8001}"
curl -sf "http://localhost:${PORT}/v1/models" > /dev/null
