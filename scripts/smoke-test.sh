#!/usr/bin/env bash
# Smoke test for Hybrid Theory stack.
# Run after `docker compose up -d` and all healthchecks pass.
set -euo pipefail

BASE_URL="${1:-http://localhost:8000}"
PASS=0
FAIL=0

pass() { PASS=$((PASS + 1)); echo "  PASS: $1"; }
fail() { FAIL=$((FAIL + 1)); echo "  FAIL: $1"; }

echo "=== Hybrid Theory Smoke Test ==="
echo "Target: ${BASE_URL}"
echo ""

# ---- 1. Health check ----
echo "[1/6] Health check"
HTTP_CODE=$(curl -sf -o /dev/null -w "%{http_code}" "${BASE_URL}/health" 2>/dev/null || echo "000")
if [ "$HTTP_CODE" = "200" ]; then
    pass "GET /health -> 200"
else
    fail "GET /health -> ${HTTP_CODE}"
fi

# ---- 2. Model listing ----
echo "[2/6] Model listing"
MODELS=$(curl -sf "${BASE_URL}/v1/models" 2>/dev/null || echo "")
if echo "$MODELS" | grep -q '"hybrid"'; then
    pass "GET /v1/models lists 'hybrid'"
else
    fail "GET /v1/models missing 'hybrid' model"
fi

# ---- 3. Non-streaming request (hybrid reasoning) ----
echo "[3/6] Non-streaming hybrid request"
RESP=$(curl -sf -X POST "${BASE_URL}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{
        "model": "hybrid",
        "messages": [
            {"role": "user", "content": "Compare the economic policies of Keynesian and Austrian economics, and discuss how each would approach a recession."}
        ],
        "include_reasoning": true,
        "hybrid_reasoning": true
    }' 2>/dev/null || echo "")
if echo "$RESP" | grep -q '"choices"'; then
    pass "POST /v1/chat/completions (non-streaming, hybrid)"
    if echo "$RESP" | grep -q '"hybrid_reasoning"'; then
        pass "Response includes reasoning metadata"
    else
        fail "Response missing reasoning metadata"
    fi
else
    fail "POST /v1/chat/completions (non-streaming, hybrid)"
fi

# ---- 4. Streaming request ----
echo "[4/6] Streaming request"
STREAM=$(curl -sf -N -X POST "${BASE_URL}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{
        "model": "hybrid",
        "messages": [
            {"role": "user", "content": "Explain the key differences between TCP and UDP protocols."}
        ],
        "stream": true,
        "hybrid_reasoning": true
    }' 2>/dev/null | head -5 || echo "")
if echo "$STREAM" | grep -q 'data:'; then
    pass "POST /v1/chat/completions (streaming)"
else
    fail "POST /v1/chat/completions (streaming)"
fi

# ---- 5. Bypass mode (simple query) ----
echo "[5/6] Bypass mode request"
BYPASS=$(curl -sf -X POST "${BASE_URL}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{
        "model": "hybrid",
        "messages": [
            {"role": "user", "content": "Hello, how are you?"}
        ],
        "include_reasoning": true,
        "hybrid_reasoning": false
    }' 2>/dev/null || echo "")
if echo "$BYPASS" | grep -q '"bypass"'; then
    pass "Bypass mode returns mode=bypass"
else
    fail "Bypass mode not detected"
fi

# ---- 6. Auto-classify (no explicit hybrid_reasoning flag) ----
echo "[6/6] Auto-classify request"
AUTO=$(curl -sf -X POST "${BASE_URL}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{
        "model": "hybrid",
        "messages": [
            {"role": "user", "content": "What is 2 + 2?"}
        ],
        "include_reasoning": true
    }' 2>/dev/null || echo "")
if echo "$AUTO" | grep -q '"choices"'; then
    pass "Auto-classify request succeeded"
else
    fail "Auto-classify request failed"
fi

# ---- Summary ----
echo ""
echo "=== Results: ${PASS} passed, ${FAIL} failed ==="
if [ "$FAIL" -gt 0 ]; then
    exit 1
fi
