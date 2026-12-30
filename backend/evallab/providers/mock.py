"""Offline mock models. Their output is demo data, never a benchmark result."""

import hashlib
import json

from ..config import ModelConfig
from ..data import find_question
from ..types import Generation

WRONG_ANSWER = "This is a wrong answer from a mock model (demo error)."


def _fraction(*parts: str) -> float:
    """A repeatable number from 0 to 1, so the same call always gives the same answer."""
    digest = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def _answer(model: ModelConfig, prompt: str) -> str:
    question = find_question(prompt)
    if question is None:
        return "Mock answer."
    if _fraction(model.model_id, prompt) < model.params["error_rate"]:
        return WRONG_ANSWER
    return question.reference


def _judge(prompt: str) -> str:
    """Return the JSON each DeepEval step expects. Fails any text with '(demo error)'."""
    bad = "(demo error)" in prompt
    if '"ReasonScore"' in prompt:
        return json.dumps({"score": 1 if bad else 9, "reason": "Demo score from the mock judge."})
    text = "wrong claim (demo error)" if bad else "correct claim"
    for schema, field in (("Statements", "statements"), ("Truths", "truths"), ("Claims", "claims")):
        if f'"title": "{schema}"' in prompt:
            return json.dumps({field: [text]})
    verdict = "no" if bad else "yes"
    return json.dumps({"verdicts": [{"verdict": verdict, "reason": "Demo verdict."}]})


def mock_generate(model: ModelConfig, prompt: str) -> Generation:
    text = _judge(prompt) if model.params["role"] == "judge" else _answer(model, prompt)
    latency = model.params["latency_s"] * (0.7 + 0.6 * _fraction("latency", model.model_id, prompt))
    return Generation(text, latency, len(prompt) // 4, max(1, len(text) // 4))
