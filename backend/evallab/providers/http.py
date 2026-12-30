"""One request builder and one response parser per provider API.

A builder returns (url, headers, body). A parser returns (text, input_tokens, output_tokens).
"""

import os
from typing import Any

from ..config import ModelConfig

Request = tuple[str, dict[str, str], dict[str, Any]]
Parsed = tuple[str, int, int]

OPENAI_STYLE_URLS = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "mistral": "https://api.mistral.ai/v1/chat/completions",
}


def build_request(model: ModelConfig, key: str, prompt: str) -> Request:
    messages = [{"role": "user", "content": prompt}]
    limit = model.max_output_tokens

    if model.provider in OPENAI_STYLE_URLS:
        limit_name = "max_tokens" if model.provider == "mistral" else "max_completion_tokens"
        body = {"model": model.model_id, "messages": messages, limit_name: limit}
        return (
            OPENAI_STYLE_URLS[model.provider],
            {"Authorization": f"Bearer {key}"},
            body | model.params,
        )
    if model.provider == "gemini":
        return (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model.model_id}:generateContent",
            {"x-goog-api-key": key},
            {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": limit} | model.params,
            },
        )
    if model.provider == "anthropic":
        return (
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": key, "anthropic-version": "2026-10-21"},
            {"model": model.model_id, "max_tokens": limit, "messages": messages} | model.params,
        )
    if model.provider == "ollama":
        host = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        options = {"num_predict": limit} | model.params
        body = {"model": model.model_id, "messages": messages, "stream": False, "options": options}
        return f"{host}/api/chat", {}, body
    raise ValueError(f"Unknown provider '{model.provider}'")


def parse_response(provider: str, data: dict[str, Any]) -> Parsed:
    if provider in OPENAI_STYLE_URLS:
        content = data["choices"][0]["message"]["content"] or ""
        if isinstance(content, list):  # Mistral can return typed chunks
            content = "".join(c["text"] for c in content if c.get("type") == "text")
        return content, data["usage"]["prompt_tokens"], data["usage"]["completion_tokens"]
    if provider == "gemini":
        parts = data["candidates"][0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = data["usageMetadata"]
        output = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
        return text, usage["promptTokenCount"], output
    if provider == "anthropic":
        text = "".join(b["text"] for b in data["content"] if b["type"] == "text")
        return text, data["usage"]["input_tokens"], data["usage"]["output_tokens"]
    if provider == "ollama":
        return data["message"]["content"], data.get("prompt_eval_count", 0), data["eval_count"]
    raise ValueError(f"Unknown provider '{provider}'")
