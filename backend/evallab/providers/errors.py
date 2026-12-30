"""Errors, and the rules that decide whether a failed response is worth retrying."""

import re

import httpx

MAX_WAIT_S = 120.0
QUOTA_PATTERN = re.compile(
    r"per ?day|\((RPD|TPD)\)|insufficient_quota|credit balance is too low", re.IGNORECASE
)


class ProviderError(Exception):
    """One call failed. Other questions may still work."""


class RetryableError(ProviderError):
    def __init__(self, message: str, wait_s: float | None = None) -> None:
        super().__init__(message)
        self.wait_s = wait_s


class ModelUnavailable(ProviderError):
    """No call to this model can work now, so stop using it for this run."""


class QuotaExhausted(ModelUnavailable):
    """The daily quota or the credit is used up."""


def requested_wait(response: httpx.Response) -> float | None:
    """Seconds the provider asked us to wait: Retry-After header, or Gemini's retryDelay."""
    try:
        return float(response.headers["retry-after"])
    except (KeyError, ValueError):
        match = re.search(r'"retryDelay":\s*"([\d.]+)s"', response.text)
        return float(match.group(1)) if match else None


def error_from_response(name: str, response: httpx.Response) -> ProviderError:
    status, body = response.status_code, response.text
    message = f"{name}: HTTP {status}: {body[:300]}"
    if status in (400, 402, 429) and QUOTA_PATTERN.search(body):
        return QuotaExhausted(message)
    if status in (401, 403, 404):
        return ModelUnavailable(message)
    if status == 429 or status >= 500:
        wait = requested_wait(response)
        if status == 429 and wait is not None and wait > MAX_WAIT_S:
            return QuotaExhausted(f"{message} (asked to wait {wait:.0f}s)")
        return RetryableError(message, wait)
    return ProviderError(message)
