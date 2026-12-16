"""Request-scoped tracing. Only allowlisted metadata goes into trace.jsonl."""

import asyncio
import math
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic

agent_trace: ContextVar[Callable[..., None] | None] = ContextVar("agent_trace", default=None)
progress_listener: ContextVar[Callable[[str], None] | None] = ContextVar("progress_listener", default=None)


def report_stage(stage: str) -> None:
    listener = progress_listener.get()
    if listener:
        listener(stage)


token_budget: ContextVar[Callable[[], int] | None] = ContextVar("token_budget", default=None)


class TokenLimitReached(Exception):
    """The remaining diagnosis budget cannot cover the next model request."""


def cap_completion(messages: list[dict], body: dict) -> int:
    """Conservative text allowance plus an estimate per image, reconciled against usage."""
    remaining = token_budget.get()
    if remaining is None:
        return 0
    estimated = 64
    for message in messages:
        content = message["content"]
        parts = [{"text": content}] if isinstance(content, str) else content
        for part in parts:
            estimated += 2048 if "image_url" in part else len(part["text"].encode("utf-8"))
    key = "max_tokens" if "max_tokens" in body else "max_completion_tokens"
    available = remaining() - estimated
    if available <= 0:
        raise TokenLimitReached
    body[key] = min(body[key], available)
    return estimated + body[key]


@contextmanager
def span(stage: str, **metadata: object) -> Iterator[dict]:
    trace = agent_trace.get()
    result: dict = {}
    if not trace:
        yield result
        return
    started = monotonic()
    trace("started", stage=stage, **metadata)
    outcome = "finished"
    try:
        yield result
    except (Exception, asyncio.CancelledError) as error:
        outcome = "cancelled" if isinstance(error, asyncio.CancelledError) else (
            "timeout" if isinstance(error, TimeoutError) else "failed"
        )
        result["error_type"] = type(error).__name__
        raise
    finally:
        trace(result.pop("outcome", outcome), stage=stage, **metadata, **result,
              duration_ms=round((monotonic() - started) * 1000))


def estimate_rub(stage: str, usage: dict) -> float | None:
    """Configured RUB per 1000 tokens, excluding discounts and caching."""
    prefix = "TUTOR" if stage == "tutor_llm" else "VLM"
    try:
        cost = 0.0
        for direction, key in (("INPUT", "prompt_tokens"), ("OUTPUT", "completion_tokens")):
            rate = float(os.environ[f"{prefix}_{direction}_RUB_PER_1K"])
            if not math.isfinite(rate) or rate < 0:
                return None
            cost += rate * usage[key] / 1000
        return round(cost, 8) if math.isfinite(cost) else None
    except (KeyError, ValueError, OverflowError):
        return None
