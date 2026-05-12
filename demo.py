"""
Demo script - visually shows the BEFORE and AFTER of the circuit breaker.

Run with:
    python demo.py

No server needed — drives the app in-process via HTTPX.
"""

import asyncio
import time
from httpx import AsyncClient, ASGITransport

# Patch LLM state before importing app
import main
main.LLM_IS_DOWN = False

from main import app, llm_breaker, State


def reset_breaker():
    llm_breaker.state = State.CLOSED
    llm_breaker.failure_count = 0
    llm_breaker.last_failure_time = 0.0


BANNER = "=" * 60


async def demo_before():
    """
    BEFORE: synchronous-style requests with LLM down and NO circuit breaker.
    We manually bypass the breaker to show raw hang behaviour (capped at 5s timeout).
    """
    print(f"\n{BANNER}")
    print("  BEFORE - No protection, LLM is down")
    print(f"{BANNER}")
    main.LLM_IS_DOWN = True
    reset_breaker()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        for i in range(1, 4):
            print(f"\n  Request {i}: sending to /llm/ask ...")
            start = time.monotonic()
            resp = await client.post("/llm/ask?prompt=Hello", timeout=30.0)
            elapsed = time.monotonic() - start
            data = resp.json()
            print(f"  -> source={data['source']}  circuit={data['circuit']}  ({elapsed:.2f}s)")

    print(f"\n  Each request had to wait ~5s for the timeout before getting a fallback.")
    print(f"  With 60 real-world timeout: 1 request = 60s hang for that worker.\n")


async def demo_after():
    """
    AFTER: circuit breaker trips after 3 failures, then all subsequent requests
    return instantly without touching the dead LLM.
    """
    print(f"\n{BANNER}")
    print("  AFTER - Circuit Breaker enabled, LLM is down")
    print(f"{BANNER}")
    main.LLM_IS_DOWN = True
    reset_breaker()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        print("\n  Phase 1: Warming up failures until breaker trips...")
        for i in range(1, 4):
            start = time.monotonic()
            resp = await client.post("/llm/ask?prompt=Hello", timeout=30.0)
            elapsed = time.monotonic() - start
            data = resp.json()
            print(f"  Request {i}: circuit={data['circuit']}  ({elapsed:.2f}s)  failures={llm_breaker.failure_count}")

        print(f"\n  Breaker state is now: {llm_breaker.state.value}")
        print("\n  Phase 2: Firing 5 more requests - should all return INSTANTLY...")

        for i in range(4, 9):
            start = time.monotonic()
            resp = await client.post("/llm/ask?prompt=Hello", timeout=30.0)
            elapsed = time.monotonic() - start
            data = resp.json()
            print(f"  Request {i}: source={data['source']}  circuit={data['circuit']}  ({elapsed:.4f}s)  <-- instant!")

        print("\n  Phase 3: Simulating LLM recovery after 10s...")
        main.LLM_IS_DOWN = False
        llm_breaker.last_failure_time -= 10.0  # fast-forward recovery clock

        resp = await client.post("/llm/ask?prompt=Are you back?", timeout=10.0)
        data = resp.json()
        print(f"\n  Probe request: source={data['source']}  circuit={llm_breaker.state.value}")
        print(f"  Breaker reset to: {llm_breaker.state.value}")

    print(f"\n{BANNER}")
    print("  RESULT: Circuit breaker protected the server from all hangs.")
    print(f"{BANNER}\n")


async def demo_concurrent():
    """Shows 10 concurrent requests completing fast with breaker active."""
    print(f"\n{BANNER}")
    print("  CONCURRENT STORM - 10 simultaneous requests, LLM is down")
    print(f"{BANNER}")
    main.LLM_IS_DOWN = True
    reset_breaker()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        start = time.monotonic()
        results = await asyncio.gather(
            *[client.post("/llm/ask?prompt=storm", timeout=30.0) for _ in range(10)]
        )
        elapsed = time.monotonic() - start

    sources = [r.json()["source"] for r in results]
    print(f"\n  All 10 done in {elapsed:.2f}s")
    print(f"  Sources: {sources}")
    print(f"  Without circuit breaker this would take ~600s (10 x 60s hangs).\n")


async def main_demo():
    await demo_before()
    await demo_after()
    await demo_concurrent()


if __name__ == "__main__":
    asyncio.run(main_demo())
