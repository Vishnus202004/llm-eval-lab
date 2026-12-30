"""Promptfoo calls this for every prompt. It uses our own generate()."""

import os
from typing import Any

from evallab.config import DB_PATH, load_config, load_env
from evallab.providers import LLMClient, ProviderError
from evallab.store import Store


def model_name() -> str:
    load_env()
    return os.getenv("EVALLAB_MODEL") or load_config().default_models[0]


def call_api(prompt: str, options: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    try:
        model = load_config().model(model_name())
        result = LLMClient(Store(DB_PATH)).generate(model, prompt)
    except ProviderError as error:
        return {"error": str(error)}
    total = result.input_tokens + result.output_tokens
    return {
        "output": result.text,
        "cost": result.cost_usd,
        "latencyMs": round(result.latency_s * 1000),
        "tokenUsage": {
            "total": total, "prompt": result.input_tokens, "completion": result.output_tokens},
    }
