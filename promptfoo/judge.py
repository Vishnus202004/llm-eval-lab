"""Promptfoo assertion: the same G-Eval accuracy score that `evallab run` uses."""

import os
from typing import Any

from evallab.config import DB_PATH, load_config, load_env
from evallab.judge import Judge
from evallab.providers import LLMClient
from evallab.store import Store


def get_assert(output: str, context: dict[str, Any]) -> dict[str, Any]:
    load_env()
    config = load_config()
    model = config.model(os.getenv("EVALLAB_JUDGE") or config.default_judge)
    values = context["vars"]
    score = Judge(LLMClient(Store(DB_PATH)), model).accuracy(
        values["question"], output, values["reference"])
    if score.value is None:
        raise RuntimeError(score.error)  # shown by Promptfoo as an error in the assertion
    return {"pass": score.value >= 0.5, "score": score.value, "reason": score.reason or ""}
