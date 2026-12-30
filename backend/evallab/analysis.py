"""Statistics for one run, and the choice of a model."""

import random
from collections.abc import Sequence
from typing import Any

from .config import ConfigError
from .metrics import METRICS
from .store import Store

RESAMPLES = 2000
MIN_COVERAGE = 0.9  # a model must have an accuracy score on this share of the questions

Values = dict[str, float]  # question id -> value


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def percentile(values: Sequence[float], percent: float) -> float:
    """Linear interpolation between the two nearest values."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def bootstrap_ci(values: Sequence[float]) -> tuple[float, float]:
    """95% interval for the mean: resample with replacement and take the middle 95%."""
    rng = random.Random(0)  # fixed seed, so a report is the same every time
    means = [mean(rng.choices(values, k=len(values))) for _ in range(RESAMPLES)]
    return percentile(means, 2.5), percentile(means, 97.5)


def paired_difference(a: Values, b: Values) -> dict[str, float] | None:
    """Mean of a - b on the questions both have, with its 95% interval."""
    common = sorted(a.keys() & b.keys())
    if not common:
        return None
    differences = [a[q] - b[q] for q in common]
    low, high = bootstrap_ci(differences)
    return {"mean": mean(differences), "low": low, "high": high, "n": len(common)}


class RunData:
    """One run loaded from the store, with values grouped by model."""

    def __init__(self, store: Store, run_id: str) -> None:
        run = store.get_run(run_id)
        if run is None:
            raise ConfigError(f"No run with ID '{run_id}'")
        self.run = run
        self.answers = store.get_answers(run_id)
        self.scores = store.get_scores(run_id)

    @property
    def models(self) -> list[str]:
        return list(self.run["models"])

    def metric(self, model: str, metric: str) -> Values:
        return {
            s["question_id"]: s["value"] for s in self.scores
            if s["model"] == model and s["metric"] == metric and s["value"] is not None
        }

    def answer_field(self, model: str, field: str) -> Values:
        return {
            a["question_id"]: a[field] for a in self.answers
            if a["model"] == model and a["error"] is None
        }


def summarize(data: RunData, model: str) -> dict[str, Any]:
    metrics = {}
    for name in METRICS:
        values = list(data.metric(model, name).values())
        if values:
            low, high = bootstrap_ci(values)
            metrics[name] = {"mean": mean(values), "low": low, "high": high, "n": len(values)}

    latency = list(data.answer_field(model, "latency_s").values())
    tokens = list(data.answer_field(model, "output_tokens").values())
    cost = list(data.answer_field(model, "cost_usd").values())
    return {
        "model": model,
        "model_id": data.run["models"][model],
        "questions": sum(a["model"] == model for a in data.answers),
        "answered": len(latency),
        "score_errors": sum(s["model"] == model and s["error"] is not None for s in data.scores),
        "metrics": metrics,
        "latency_p50_s": percentile(latency, 50) if latency else None,
        "latency_p95_s": percentile(latency, 95) if latency else None,
        "tokens_per_s": sum(tokens) / sum(latency) if latency and sum(latency) else None,
        "cost_per_1k_usd": mean(cost) * 1000 if cost else None,
    }


def recommend(data: RunData, summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick the most accurate model. Among models too close to call, pick the cheapest.

    Two models are too close to call when the 95% interval of their accuracy
    difference, on the same questions, includes zero.
    """
    accuracy = {s["model"]: data.metric(s["model"], "accuracy") for s in summaries}
    by_name = {s["model"]: s for s in summaries}
    eligible = [
        name for name, s in by_name.items()
        if s["questions"] and len(accuracy[name]) >= MIN_COVERAGE * s["questions"]
    ]
    excluded = [name for name in by_name if name not in eligible]
    if not eligible:
        return {"model": None, "reason": "No model has enough scored answers yet.",
                "too_close": [], "comparisons": [], "excluded": excluded}

    leader = max(eligible, key=lambda name: mean(list(accuracy[name].values())))
    comparisons = []
    for name in eligible:
        difference = paired_difference(accuracy[leader], accuracy[name])
        if name != leader and difference:
            close = difference["low"] <= 0 <= difference["high"]
            comparisons.append(
                {"leader": leader, "other": name, "too_close": close, **difference})
    group = [leader] + [c["other"] for c in comparisons if c["too_close"]]
    choice = min(group, key=lambda n: (by_name[n]["cost_per_1k_usd"], by_name[n]["latency_p95_s"]))

    if len(eligible) == 1:
        reason = "It is the only model with enough scored answers, so there is nothing to compare."
    elif len(group) == 1:
        reason = "Its accuracy is higher than every other model's by more than chance explains."
    else:
        reason = (f"Accuracy is too close to call between {', '.join(group)}. "
                  f"{choice} has the lowest list price of these.")
    return {"model": choice, "reason": reason, "too_close": group if len(group) > 1 else [],
            "comparisons": comparisons, "excluded": excluded}
