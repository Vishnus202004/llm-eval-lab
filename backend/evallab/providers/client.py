"""generate(): the one function used to call every model."""

import hashlib
import json
import os
import random
import time
from collections.abc import Callable
from dataclasses import replace

import httpx

from ..config import ModelConfig
from ..store import Store
from .errors import (
    ModelUnavailable,
    ProviderError,
    RetryableError,
    error_from_response,
)
from .http import build_request, parse_response
from .mock import mock_generate
from .ratelimit import RateLimiter
from ..types import Generation

MAX_ATTEMPTS = 4


def cache_key(model: ModelConfig, prompt: str) -> str:
    """Everything that can change the answer. Price is left out on purpose."""
    parts = [model.full_id, model.params, model.max_output_tokens, prompt]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


class LLMClient:
    def __init__(
        self,
        store: Store,
        fresh: bool = False,
        http: httpx.Client | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.store = store
        self.fresh = fresh
        self.http = http or httpx.Client(timeout=120)
        self.clock = clock
        self.sleep = sleep
        self.limiters: dict[str, RateLimiter] = {}

    def generate(self, model: ModelConfig, prompt: str) -> Generation:
        key = cache_key(model, prompt)
        result = None if self.fresh else self.store.get_cached(key)
        if result is None:
            result = mock_generate(model, prompt) if model.is_mock else self._call(model, prompt)
            self.store.put_cached(key, result)
        # Cost is worked out here so that a price change also applies to cached calls.
        return replace(result, cost_usd=model.cost(result.input_tokens, result.output_tokens))

    def _call(self, model: ModelConfig, prompt: str) -> Generation:
        """Send the request, and retry on 429, 5xx and network errors."""
        api_key = os.getenv(model.key_name, "") if model.key_name else ""
        if model.key_name and not api_key:
            raise ModelUnavailable(f"{model.name}: {model.key_name} is not set in .env")

        # Limits are per provider model, so two config names for one model share a limiter.
        limiter = self.limiters.setdefault(
            model.full_id, RateLimiter(model.rpm, self.clock, self.sleep)
        )
        for attempt in range(1, MAX_ATTEMPTS + 1):
            limiter.wait()
            try:
                return self._send(model, api_key, prompt)
            except RetryableError as error:
                if attempt == MAX_ATTEMPTS:
                    raise
                backoff = 2**attempt + random.random()
                self.sleep(max(backoff, error.wait_s or 0))
        raise AssertionError("unreachable")

    def _send(self, model: ModelConfig, api_key: str, prompt: str) -> Generation:
        """One HTTP request. The timer covers only this, not waiting or retries."""
        url, headers, body = build_request(model, api_key, prompt)
        start = self.clock()
        try:
            response = self.http.post(url, headers=headers, json=body)
        except httpx.TransportError as error:
            if model.provider == "ollama" and isinstance(error, httpx.ConnectError):
                raise ModelUnavailable(f"{model.name}: cannot reach Ollama. Is it running?") from error
            raise RetryableError(f"{model.name}: {type(error).__name__}: {error}") from error
        latency = self.clock() - start

        if response.status_code != 200:
            raise error_from_response(model.name, response)
        try:
            text, input_tokens, output_tokens = parse_response(model.provider, response.json())
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ProviderError(f"{model.name}: unexpected response: {response.text[:300]}") from error
        if not text.strip():
            raise ProviderError(f"{model.name}: empty answer (blocked, or out of output tokens)")
        return Generation(text.strip(), latency, input_tokens, output_tokens)
