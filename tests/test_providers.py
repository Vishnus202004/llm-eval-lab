import json

import httpx
import pytest

from evallab.config import Config
from evallab.providers import LLMClient, ModelUnavailable, ProviderError, QuotaExhausted
from evallab.providers.ratelimit import RateLimiter
from evallab.store import Store

OPENAI_OK = {
    "choices": [{"message": {"content": "Paris"}}],
    "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
}
RESPONSES = {
    "gpt-oss": OPENAI_OK,
    "openai": OPENAI_OK,
    "mistral": {
        "choices": [{"message": {"content": [
            {"type": "thinking", "thinking": []}, {"type": "text", "text": "Paris"}]}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
    },
    "gemini": {
        "candidates": [{"content": {"parts": [
            {"text": "thinking...", "thought": True}, {"text": "Paris"}]}}],
        "usageMetadata": {
            "promptTokenCount": 1000, "candidatesTokenCount": 150, "thoughtsTokenCount": 50},
    },
    "claude": {
        "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": "Paris"}],
        "usage": {"input_tokens": 1000, "output_tokens": 200},
    },
    "llama": {"message": {"content": "Paris"}, "prompt_eval_count": 1000, "eval_count": 200},
}


class FakeTime:
    """A clock that moves only when something sleeps or a fake request takes time."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeServer:
    """Returns the queued responses in order. Each request takes 0.5 seconds."""

    def __init__(self, store: Store, *responses: httpx.Response | Exception, fresh: bool = False):
        self.time = FakeTime()
        self.queue = list(responses)
        self.requests: list[httpx.Request] = []
        self.client = LLMClient(
            store, fresh, httpx.Client(transport=httpx.MockTransport(self.handle)),
            self.time.clock, self.time.sleep,
        )

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.time.now += 0.5
        response = self.queue.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture(autouse=True)
def fake_keys(offline: None, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GEMINI", "GROQ", "OPENAI", "ANTHROPIC", "MISTRAL"):
        monkeypatch.setenv(f"{name}_API_KEY", "test-key")


@pytest.mark.parametrize("name", RESPONSES)
def test_every_provider_returns_the_same_shape(name: str, config: Config, store: Store) -> None:
    server = FakeServer(store, httpx.Response(200, json=RESPONSES[name]))
    model = config.model(name)
    result = server.client.generate(model, "Capital of France?")
    assert (result.text, result.input_tokens, result.output_tokens) == ("Paris", 1000, 200)
    assert result.latency_s == 0.5
    assert result.cost_usd == pytest.approx((1000 * model.input_price + 200 * model.output_price) / 1e6)
    assert "Capital of France?" in server.requests[0].content.decode()


def test_keys_go_in_headers_not_in_the_url(config: Config, store: Store) -> None:
    server = FakeServer(store, httpx.Response(200, json=RESPONSES["gemini"]))
    server.client.generate(config.model("gemini"), "hi")
    assert server.requests[0].headers["x-goog-api-key"] == "test-key"
    assert "test-key" not in str(server.requests[0].url)


def test_params_are_merged_into_the_body(config: Config, store: Store) -> None:
    server = FakeServer(store, httpx.Response(200, json=OPENAI_OK))
    server.client.generate(config.model("gpt-oss"), "hi")
    assert json.loads(server.requests[0].content)["reasoning_effort"] == "low"


@pytest.mark.parametrize("failure", [
    httpx.Response(429, text="slow down"), httpx.Response(503, text="overloaded"),
    httpx.ReadTimeout("timed out"),
])
def test_retry_is_not_counted_in_latency(
    failure: httpx.Response | Exception, config: Config, store: Store
) -> None:
    server = FakeServer(store, failure, httpx.Response(200, json=RESPONSES["gemini"]))
    result = server.client.generate(config.model("gemini"), "hi")
    assert len(server.requests) == 2
    assert result.latency_s == 0.5
    assert server.time.now > 2


def test_waits_as_long_as_the_provider_asks(config: Config, store: Store) -> None:
    ok = httpx.Response(200, json=RESPONSES["gemini"])
    server = FakeServer(store, httpx.Response(429, headers={"retry-after": "40"}), ok)
    server.client.generate(config.model("gemini"), "hi")
    assert 40 in server.time.sleeps

    delay = httpx.Response(429, text='{"details": [{"retryDelay": "33s"}]}')
    server = FakeServer(store, delay, ok)
    server.client.generate(config.model("gemini"), "hello")
    assert 33 in server.time.sleeps


def test_gives_up_after_four_attempts(config: Config, store: Store) -> None:
    server = FakeServer(store, *[httpx.Response(500, text="down")] * 9)
    with pytest.raises(ProviderError):
        server.client.generate(config.model("gemini"), "hi")
    assert len(server.requests) == 4


@pytest.mark.parametrize("status, body, headers", [
    (429, '{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}', {}),
    (429, "Rate limit reached on requests per day (RPD): Limit 100", {}),
    (429, '{"error": {"code": "insufficient_quota"}}', {}),
    (400, "Your credit balance is too low", {}),
    (429, "slow down", {"retry-after": "3600"}),
])
def test_daily_quota_stops_at_once(
    status: int, body: str, headers: dict[str, str], config: Config, store: Store
) -> None:
    server = FakeServer(store, httpx.Response(status, text=body, headers=headers))
    with pytest.raises(QuotaExhausted):
        server.client.generate(config.model("gemini"), "hi")
    assert len(server.requests) == 1 and server.time.sleeps == []


def test_per_minute_limit_is_not_a_daily_quota(config: Config, store: Store) -> None:
    body = '{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}'
    server = FakeServer(
        store, httpx.Response(429, text=body), httpx.Response(200, json=RESPONSES["gemini"]))
    assert server.client.generate(config.model("gemini"), "hi").text == "Paris"


@pytest.mark.parametrize("status, expected, requests", [(400, ProviderError, 1), (401, ModelUnavailable, 1)])
def test_bad_requests_are_not_retried(
    status: int, expected: type[Exception], requests: int, config: Config, store: Store
) -> None:
    server = FakeServer(store, httpx.Response(status, text="no"))
    with pytest.raises(expected):
        server.client.generate(config.model("gemini"), "hi")
    assert len(server.requests) == requests


def test_empty_answer_is_an_error_and_is_not_cached(config: Config, store: Store) -> None:
    empty = {"candidates": [{"finishReason": "SAFETY"}], "usageMetadata": {"promptTokenCount": 5}}
    server = FakeServer(
        store, httpx.Response(200, json=empty), httpx.Response(200, json=RESPONSES["gemini"]))
    with pytest.raises(ProviderError):
        server.client.generate(config.model("gemini"), "hi")
    assert server.client.generate(config.model("gemini"), "hi").text == "Paris"


def test_missing_key_and_stopped_ollama_are_clear(
    config: Config, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(ModelUnavailable, match="GEMINI_API_KEY is not set"):
        FakeServer(store).client.generate(config.model("gemini"), "hi")
    with pytest.raises(ModelUnavailable, match="Is it running"):
        FakeServer(store, httpx.ConnectError("refused")).client.generate(config.model("llama"), "hi")


def test_cache_saves_a_call_and_fresh_skips_it(config: Config, store: Store) -> None:
    ok = httpx.Response(200, json=RESPONSES["gemini"])
    first = FakeServer(store, ok).client.generate(config.model("gemini"), "hi")
    cached = FakeServer(store).client.generate(config.model("gemini"), "hi")
    assert not first.cached and cached.cached
    assert (cached.text, cached.latency_s, cached.cost_usd) == (first.text, first.latency_s, first.cost_usd)

    server = FakeServer(store, ok, fresh=True)
    assert not server.client.generate(config.model("gemini"), "hi").cached
    assert len(server.requests) == 1


def test_rate_limiter_spaces_calls() -> None:
    time = FakeTime()
    limiter = RateLimiter(rpm=30, clock=time.clock, sleep=time.sleep)
    for _ in range(3):
        limiter.wait()
    assert time.now == 4  # 0s, 2s, 4s


def test_mock_models_are_repeatable(config: Config, store: Store) -> None:
    client = LLMClient(store, fresh=True)
    first = client.generate(config.model("mock-good"), "hi")
    assert client.generate(config.model("mock-good"), "hi") == first
