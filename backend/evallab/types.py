from dataclasses import dataclass


@dataclass(frozen=True)
class Generation:
    text: str
    latency_s: float  # the successful request only, without waiting or retries
    input_tokens: int
    output_tokens: int  # includes reasoning tokens, because they are billed
    cost_usd: float = 0.0
    cached: bool = False
