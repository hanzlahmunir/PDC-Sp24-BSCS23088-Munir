"""
Test suite for the Circuit Breaker implementation.

Covers:
  1. Normal operation (CLOSED state) — LLM responds fine.
  2. Failure accumulation — breaker trips to OPEN after threshold.
  3. OPEN state — requests return fallback immediately without touching LLM.
  4. Recovery — after recovery_timeout, breaker moves to HALF_OPEN, resets on success.
  5. Concurrent storm — 10 simultaneous requests while LLM is down; none hang.
  6. X-Student-ID header present on every response.

Run with:
    pytest test_circuit_breaker.py -v
"""

import asyncio
import time
import pytest
from httpx import AsyncClient, ASGITransport
from main import app, llm_breaker, State


def reset_breaker():
    llm_breaker.state = State.CLOSED
    llm_breaker.failure_count = 0
    llm_breaker.last_failure_time = 0.0


@pytest.fixture(autouse=True)
def clean_state():
    """Reset breaker and LLM flag before and after every test."""
    import main as _main
    reset_breaker()
    _main.LLM_IS_DOWN = False
    yield
    reset_breaker()
    _main.LLM_IS_DOWN = False


# ---------------------------------------------------------------------------
# 1. Normal operation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_normal_operation_returns_llm_response():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/llm/ask?prompt=Hello")
    assert resp.status_code == 200
    data = resp.json()
    assert data["source"] == "llm"
    assert data["circuit"] == "CLOSED"
    assert "Hello" in data["response"]


# ---------------------------------------------------------------------------
# 2. X-Student-ID header on every response
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_student_id_header_present():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.headers.get("x-student-id") == "BSCS23088"


@pytest.mark.asyncio
async def test_student_id_header_on_llm_endpoint():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/llm/ask?prompt=test")
    assert resp.headers.get("x-student-id") == "BSCS23088"


# ---------------------------------------------------------------------------
# 3. Breaker trips after failure threshold
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_breaker_trips_after_threshold():
    import main as _main
    _main.LLM_IS_DOWN = True

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Fire requests up to the threshold (each times out in ≤5 s)
        for _ in range(3):
            resp = await client.post("/llm/ask?prompt=test", timeout=10.0)
            assert resp.json()["source"] == "fallback"

        status = await client.get("/circuit-status")
    assert status.json()["state"] == "OPEN"


# ---------------------------------------------------------------------------
# 4. OPEN state — immediate fallback, no LLM contact
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_open_state_returns_fallback_immediately():
    # Manually trip the breaker
    llm_breaker.state = State.OPEN
    llm_breaker.last_failure_time = time.monotonic()

    start = time.monotonic()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/llm/ask?prompt=test", timeout=5.0)
    elapsed = time.monotonic() - start

    data = resp.json()
    assert data["source"] == "fallback"
    assert data["circuit"] == "OPEN"
    # Must return in well under 1 second — not waiting for LLM timeout
    assert elapsed < 1.0, f"Expected instant fallback but took {elapsed:.2f}s"


# ---------------------------------------------------------------------------
# 5. Recovery: HALF_OPEN → CLOSED on success
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_half_open_resets_on_success():
    # Trip the breaker, reset failure count, then backdate past recovery_timeout
    llm_breaker.state = State.OPEN
    llm_breaker.failure_count = 0
    llm_breaker.last_failure_time = time.monotonic() - 15.0  # 15s ago > 10s timeout

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # LLM is up (clean_state fixture ensures this)
        resp = await client.post("/llm/ask?prompt=probe", timeout=10.0)

    data = resp.json()
    assert data["source"] == "llm", "Probe request should reach the LLM"
    assert llm_breaker.state == State.CLOSED, "Breaker should reset to CLOSED after success"


# ---------------------------------------------------------------------------
# 6. Concurrent storm — none should hang
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_concurrent_requests_do_not_hang_when_llm_is_down():
    """
    Fires 10 concurrent requests while LLM is down.
    Without the circuit breaker each would hang for ~60s (600s total).
    With it they should ALL complete within 20 seconds.
    """
    import main as _main
    _main.LLM_IS_DOWN = True

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        start = time.monotonic()
        responses = await asyncio.gather(
            *[client.post("/llm/ask?prompt=concurrent", timeout=30.0) for _ in range(10)]
        )
        elapsed = time.monotonic() - start

    for resp in responses:
        assert resp.json()["source"] == "fallback"

    assert elapsed < 20.0, (
        f"10 concurrent requests took {elapsed:.1f}s — circuit breaker not working!"
    )
    print(f"\n[PASS] 10 concurrent requests completed in {elapsed:.2f}s (expected < 20s)")
