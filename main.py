"""
StudySync FastAPI backend — Problem 3: Circuit Breaker for LLM fault tolerance.
"""

import asyncio
import time
from enum import Enum
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

# ---------------------------------------------------------------------------
# Middleware: inject X-Student-ID on every response
# ---------------------------------------------------------------------------

class StudentIDMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Student-ID"] = "BSCS23088"
        return response


# ---------------------------------------------------------------------------
# Circuit Breaker
# ---------------------------------------------------------------------------

class State(Enum):
    CLOSED = "CLOSED"        # normal — requests flow through
    OPEN = "OPEN"            # tripped — requests fail immediately
    HALF_OPEN = "HALF_OPEN"  # probing — one test request allowed


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 3, recovery_timeout: float = 10.0):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.state = State.CLOSED
        self.failure_count = 0
        self.last_failure_time: float = 0.0

    def _trip(self):
        self.state = State.OPEN
        self.last_failure_time = time.monotonic()
        print(f"[CircuitBreaker] TRIPPED -> OPEN after {self.failure_count} failures")

    def _reset(self):
        self.state = State.CLOSED
        self.failure_count = 0
        print("[CircuitBreaker] RESET -> CLOSED")

    def allow_request(self) -> bool:
        if self.state == State.CLOSED:
            return True
        if self.state == State.OPEN:
            if time.monotonic() - self.last_failure_time >= self.recovery_timeout:
                self.state = State.HALF_OPEN
                print("[CircuitBreaker] PROBING -> HALF_OPEN")
                return True
            return False
        # HALF_OPEN: let exactly one request through
        return True

    def record_success(self):
        if self.state == State.HALF_OPEN:
            self._reset()
        else:
            self.failure_count = 0

    def record_failure(self):
        self.failure_count += 1
        if self.state == State.HALF_OPEN or self.failure_count >= self.failure_threshold:
            self._trip()


# One shared breaker instance for the LLM dependency
llm_breaker = CircuitBreaker(failure_threshold=3, recovery_timeout=10.0)


# ---------------------------------------------------------------------------
# Simulated LLM call
# ---------------------------------------------------------------------------

# Toggle this to simulate the LLM being down
LLM_IS_DOWN = False

async def call_llm(prompt: str) -> str:
    """Simulates an external LLM API call that can hang/fail."""
    if LLM_IS_DOWN:
        await asyncio.sleep(60)  # simulates a 60-second timeout hang
        raise RuntimeError("LLM API timed out")
    await asyncio.sleep(0.2)    # normal latency
    return f"LLM response to: '{prompt}'"


async def call_llm_with_timeout(prompt: str, timeout: float = 5.0) -> str:
    """Wraps the LLM call with an asyncio timeout so we never block forever."""
    return await asyncio.wait_for(call_llm(prompt), timeout=timeout)


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="StudySync API")
app.add_middleware(StudentIDMiddleware)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/circuit-status")
async def circuit_status():
    return {
        "state": llm_breaker.state.value,
        "failure_count": llm_breaker.failure_count,
        "failure_threshold": llm_breaker.failure_threshold,
    }


@app.post("/llm/ask")
async def ask_llm(prompt: str = "Tell me something"):
    """
    LLM endpoint protected by the circuit breaker.

    CLOSED  → calls LLM normally.
    OPEN    → rejects immediately with a cached fallback (no hang).
    HALF_OPEN → sends one probe; resets on success, re-trips on failure.
    """
    if not llm_breaker.allow_request():
        # Fast fallback — circuit is OPEN, don't even touch the LLM
        return {
            "source": "fallback",
            "circuit": llm_breaker.state.value,
            "response": "The AI tutor is temporarily unavailable. Please try again in a moment.",
        }

    try:
        result = await call_llm_with_timeout(prompt, timeout=5.0)
        llm_breaker.record_success()
        return {"source": "llm", "circuit": llm_breaker.state.value, "response": result}
    except Exception as exc:
        llm_breaker.record_failure()
        # Return a graceful fallback instead of a 500
        return {
            "source": "fallback",
            "circuit": llm_breaker.state.value,
            "response": "The AI tutor is temporarily unavailable. Please try again in a moment.",
            "error": str(exc),
        }


@app.post("/admin/set-llm-down")
async def set_llm_down(down: bool = True):
    """Test helper — toggle LLM failure simulation."""
    global LLM_IS_DOWN
    LLM_IS_DOWN = down
    return {"llm_is_down": LLM_IS_DOWN}
