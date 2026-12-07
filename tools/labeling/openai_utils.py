"""Shared async OpenAI client, retry, concurrency, and token-usage helpers for Stages 4 and 5."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import os
import random
from typing import Any, Awaitable, Callable, Sequence, TypeVar

import openai
from openai import AsyncOpenAI
from tqdm import tqdm

from tools.labeling.common import load_env

T = TypeVar("T")


def is_retryable(exc: Exception) -> bool:
    """Return True for transient OpenAI / network errors safe to retry with backoff."""
    if isinstance(
        exc,
        (
            openai.RateLimitError,
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.InternalServerError,
            TimeoutError,
        ),
    ):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code in (408, 409, 429) or exc.status_code >= 500
    return False


async def call_with_retries(
    coro_factory: Callable[[], Awaitable[T]],
    *,
    name: str,
    max_retries: int = 4,
) -> T:
    """Execute an async OpenAI call with exponential backoff and Retry-After support."""
    for attempt in range(max_retries + 1):
        try:
            return await coro_factory()
        except Exception as exc:
            if not is_retryable(exc) or attempt >= max_retries:
                raise
            headers = getattr(getattr(exc, "response", None), "headers", None) or {}
            try:
                retry_after = float(headers.get("retry-after", 0) or 0)
            except ValueError:
                retry_after = 0.0
            delay = max(min(2.0 * (2**attempt), 60.0) + random.uniform(0.0, 1.0), retry_after)
            tqdm.write(f"[WARN] {name}: {type(exc).__name__} — retry {attempt + 1}/{max_retries} in {delay:.1f}s")
            await asyncio.sleep(delay)
    raise RuntimeError("Unreachable")


@asynccontextmanager
async def managed_openai_client(
    client: Any | None,
    *,
    api_key: str | None = None,
    timeout: float = 120.0,
) -> Any:
    """Yield an injected client or create/close an AsyncOpenAI client from env."""
    owns_client = client is None
    if owns_client:
        load_env()
        resolved_key = (api_key or os.environ.get("OPENAI_API_KEY", "")).strip()
        if not resolved_key:
            raise RuntimeError("OPENAI_API_KEY is not set (environment variable or .env).")
        client = AsyncOpenAI(api_key=resolved_key, timeout=timeout, max_retries=0)
    try:
        yield client
    finally:
        if owns_client and hasattr(client, "close"):
            await client.close()


def accumulate_usage(target: Any, usage: Any) -> None:
    """Add OpenAI token usage (SDK object or raw Batch dict) onto a report/stats dataclass."""
    if not usage:
        return
    if isinstance(usage, dict):
        get = usage.get
        details = usage.get("input_tokens_details") or {}
        cached = details.get("cached_tokens") if isinstance(details, dict) else 0
    else:
        get = lambda key: getattr(usage, key, 0)  # noqa: E731
        details = getattr(usage, "input_tokens_details", None)
        cached = getattr(details, "cached_tokens", 0) if details else 0

    target.input_tokens += get("input_tokens") or 0
    target.output_tokens += get("output_tokens") or 0
    target.total_tokens += get("total_tokens") or 0
    target.cached_tokens += cached or 0


async def run_concurrent_with_warmup(
    items: Sequence[T],
    worker: Callable[[T, tqdm], Awaitable[None]],
    *,
    concurrency: int,
    desc: str,
    show_progress: bool = True,
    initial_postfix: dict[str, Any] | None = None,
) -> None:
    """Process the first item serially (cache warmup), then fan out with bounded concurrency."""
    if not items:
        return
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _bounded(item: T, pbar: tqdm) -> None:
        async with sem:
            await worker(item, pbar)

    with tqdm(total=len(items), desc=desc, unit="img", disable=not show_progress) as pbar:
        if initial_postfix:
            pbar.set_postfix(**initial_postfix)
        rest = items
        if concurrency > 1 and len(items) > 1:
            await _bounded(items[0], pbar)
            rest = items[1:]
        await asyncio.gather(*(_bounded(item, pbar) for item in rest))
