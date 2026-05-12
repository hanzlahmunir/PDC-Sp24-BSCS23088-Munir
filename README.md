Hanzlah Munir — BSCS23088

# PDC Assignment 2 — Building Resilient Distributed Systems

**Problem implemented:** Problem 3 — Fault Tolerance via Circuit Breaker pattern for the LLM API.

---

## How it works

The `CircuitBreaker` class in `main.py` wraps every call to the external LLM API and moves through three states:

| State | Behaviour |
|-----------|------------------------------------------------------------------|
| CLOSED | Normal — requests reach the LLM. |
| OPEN | Tripped — requests return a cached fallback instantly, no hang. |
| HALF_OPEN | Recovery probe — one request gets through; resets on success. |

A `StudentIDMiddleware` injects `X-Student-ID: BSCS23088` on every API response.

---

## Project structure

```
main.py                  FastAPI app + CircuitBreaker + middleware
test_circuit_breaker.py  pytest test suite (6 test cases)
demo.py                  Visual before/after demo script
requirements.txt         Python dependencies
```

---

## Setup

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Run the server

```bash
uvicorn main:app --reload
```

API docs available at `http://localhost:8000/docs`

Key endpoints:
- `POST /llm/ask?prompt=<text>` — LLM endpoint protected by circuit breaker
- `GET  /circuit-status`         — View current breaker state
- `POST /admin/set-llm-down?down=true` — Toggle LLM failure for testing

---

## Run the tests

```bash
pytest test_circuit_breaker.py -v
```

Tests cover:
1. Normal LLM response in CLOSED state
2. `X-Student-ID` header present on every response
3. Breaker trips to OPEN after 3 consecutive failures
4. OPEN state returns instant fallback (< 1 second)
5. HALF_OPEN → CLOSED reset on successful probe
6. 10 concurrent requests complete in < 20s even when LLM is down

---

## Run the visual demo

```bash
python demo.py
```

Shows three phases:
- **BEFORE** — each failing request waits for the full timeout
- **AFTER** — breaker trips, subsequent requests return instantly
- **Concurrent storm** — 10 simultaneous requests all return fast
