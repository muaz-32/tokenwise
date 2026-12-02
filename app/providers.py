"""LLM provider adapters, all streaming-first.

* Groq and Gemini expose OpenAI-compatible chat endpoints, so one small httpx
  adapter covers both (no heavyweight SDKs needed).
* Claude goes through the official `anthropic` SDK.
* MockProvider makes the whole app runnable with zero API keys (demo mode, tests).

Every provider implements `stream()`, an async generator that yields text
deltas (str) and finishes with exactly one `LLMResult` carrying usage and
timings. `complete()` is a thin helper that drains the stream.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from .catalog import ModelSpec
from .tokens import estimate_tokens


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: int  # full generation time
    ttft_ms: int = 0  # time to first token
    usage_estimated: bool = False


class ProviderError(Exception):
    def __init__(self, message: str, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


StreamItem = str | LLMResult


async def complete(provider, model: ModelSpec, system: str, user: str, max_tokens: int) -> LLMResult:
    result = None
    async for item in provider.stream(model, system, user, max_tokens):
        if isinstance(item, LLMResult):
            result = item
    if result is None:
        raise ProviderError(f"{model.id}: stream ended without a result")
    return result


class OpenAICompatProvider:
    def __init__(self, name: str, base_url: str, api_key: str, timeout_s: float):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=10.0))

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    async def stream(self, model: ModelSpec, system: str, user: str, max_tokens: int) -> AsyncIterator[StreamItem]:
        payload = {
            "model": model.id,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": 0.2,
            "stream": True,
            "stream_options": {"include_usage": True},
            **model.extra_params,
        }
        t0 = time.perf_counter()
        ttft = None
        parts: list[str] = []
        usage: dict = {}
        try:
            async with self._client.stream(
                "POST", f"{self.base_url}/chat/completions", json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
            ) as r:
                if r.status_code >= 400:
                    body = (await r.aread()).decode(errors="replace")[:200]
                    retryable = r.status_code in (404, 408, 429) or r.status_code >= 500
                    raise ProviderError(f"{self.name} HTTP {r.status_code}: {body}", retryable)
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    # Usage arrives on the final chunk (OpenAI style) or under x_groq.
                    usage = chunk.get("usage") or (chunk.get("x_groq") or {}).get("usage") or usage
                    for choice in chunk.get("choices") or []:
                        delta = (choice.get("delta") or {}).get("content")
                        if delta:
                            if ttft is None:
                                ttft = int((time.perf_counter() - t0) * 1000)
                            parts.append(delta)
                            yield delta
        except httpx.HTTPError as e:  # timeouts, DNS, connection resets, mid-stream drops
            raise ProviderError(f"{self.name}: {type(e).__name__}") from e
        text = "".join(parts).strip()
        latency = int((time.perf_counter() - t0) * 1000)
        if usage.get("prompt_tokens") is not None:
            yield LLMResult(text, usage["prompt_tokens"], usage.get("completion_tokens", 0), latency, ttft or latency)
        else:
            yield LLMResult(text, estimate_tokens(system + user), estimate_tokens(text), latency, ttft or latency, True)


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str, timeout_s: float):
        self.api_key = api_key
        self._client = None
        if api_key:
            import anthropic

            self._anthropic = anthropic
            self._client = anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout_s, max_retries=1)

    @property
    def available(self) -> bool:
        return self._client is not None

    async def stream(self, model: ModelSpec, system: str, user: str, max_tokens: int) -> AsyncIterator[StreamItem]:
        a = self._anthropic
        t0 = time.perf_counter()
        ttft = None
        try:
            # Server-side fallbacks: if a safety classifier declines, Anthropic
            # retries on a suitable model instead of failing the request.
            async with self._client.beta.messages.stream(
                model=model.id,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": "low"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                async for text in stream.text_stream:
                    if ttft is None:
                        ttft = int((time.perf_counter() - t0) * 1000)
                    yield text
                final = await stream.get_final_message()
        except a.RateLimitError as e:
            raise ProviderError("anthropic: rate limited") from e
        except a.APIStatusError as e:
            raise ProviderError(f"anthropic HTTP {e.status_code}", e.status_code >= 500) from e
        except a.APIConnectionError as e:
            raise ProviderError("anthropic: connection error") from e
        latency = int((time.perf_counter() - t0) * 1000)
        if final.stop_reason == "refusal":
            raise ProviderError("anthropic: request declined", retryable=False)
        text = "".join(b.text for b in final.content if b.type == "text").strip()
        yield LLMResult(text, final.usage.input_tokens, final.usage.output_tokens, latency, ttft or latency)


class MockProvider:
    """Deterministic stand-in used when no API keys are configured."""

    name = "mock"
    available = True

    def __init__(self, delay_scale: float = 1.0):
        self.delay_scale = delay_scale

    async def stream(self, model: ModelSpec, system: str, user: str, max_tokens: int) -> AsyncIterator[StreamItem]:
        t0 = time.perf_counter()
        think = {"small": 0.12, "medium": 0.3, "large": 0.55}.get(model.tier, 0.7)
        await asyncio.sleep(think * self.delay_scale)  # simulated time-to-first-token
        question = user.rsplit("Question:", 1)[-1].strip()[:300]
        has_context = "<context>" in user
        digest = hashlib.sha1(question.encode()).hexdigest()[:8]
        text = (
            f"**Demo mode** — no provider API key is configured, so `{model.id}` is a mock.\n\n"
            f"The router sent this to the **{model.tier}** tier. "
            + ("Retrieved code context was attached to the prompt. " if has_context else "")
            + f"Add a free `GROQ_API_KEY` to get real answers.\n\n_(answer id {digest})_"
        )
        ttft = int((time.perf_counter() - t0) * 1000)
        words = text.split(" ")
        for i, w in enumerate(words):
            yield w if i == 0 else " " + w
            await asyncio.sleep(0.018 * self.delay_scale)
        latency = int((time.perf_counter() - t0) * 1000)
        yield LLMResult(text, estimate_tokens(system + user), estimate_tokens(text) + 40, latency, ttft, True)
