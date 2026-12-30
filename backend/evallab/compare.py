"""Regression check: a run against its baseline, on the same questions."""

from typing import Any

from .analysis import MIN_COVERAGE, RunData, Values, mean, paired_difference, percentile
from .config import ConfigError
from .metrics import METRICS


class NotComparable(ConfigError):
    """The two runs did not measure the same thing."""


def check_comparable(run: dict[str, Any], baseline: dict[str, Any]) -> None:
    for field, label in (
        ("dataset", "datasets"), ("dataset_hash", "dataset versions"), ("judge_id", "judges")
    ):
        if run[field] != baseline[field]:
            raise NotComparable(f"Different {label}: {run[field]} and {baseline[field]}")
    if "running" in (run["status"], baseline["status"]):
        raise NotComparable("One of the runs has not finished")
    if not run["models"].keys() & baseline["models"].keys():
        raise NotComparable("The runs have no model name in common")


def _values(data: RunData, model: str, metric: str) -> Values:
    if metric == "latency_p95_s":
        return data.answer_field(model, "latency_s")
    if metric == "cost_per_1k_usd":
        return {q: cost * 1000 for q, cost in data.answer_field(model, "cost_usd").items()}
    return data.metric(model, metric)


def compare_metric(metric: str, new: Values, old: Values, rule: dict[str, Any]) -> dict[str, Any] | None:
    """Return None when neither run has this metric."""
    if not new and not old:
        return None
    row = {"metric": metric, "limit": rule["max_worsening"], "kind": rule["kind"], "n": 0,
           "baseline": None, "current": None, "worsening": None, "interval": None}
    common = sorted(new.keys() & old.keys())
    if not common or len(common) < MIN_COVERAGE * len(old):
        return row | {"n": len(common), "status": "too few"}

    after, before = [new[q] for q in common], [old[q] for q in common]
    is_p95 = metric == "latency_p95_s"
    current, base = (
        (percentile(after, 95), percentile(before, 95)) if is_p95 else (mean(after), mean(before)))
    higher_is_better = metric in METRICS and METRICS[metric].higher_is_better
    worsening = base - current if higher_is_better else current - base
    if rule["kind"] == "relative":
        worsening = worsening / base if base else (1.0 if worsening > 0 else 0.0)

    difference = None if is_p95 else paired_difference(new, old)
    return row | {
        "n": len(common), "baseline": base, "current": current, "worsening": worsening,
        "interval": difference and [difference["low"], difference["high"]],
        "status": "worse" if worsening > rule["max_worsening"] + 1e-9 else "ok",
    }


def compare_runs(
    current: RunData, baseline: RunData, thresholds: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    check_comparable(current.run, baseline.run)
    shared = [name for name in current.models if name in baseline.run["models"]]
    models = []
    for name in shared:
        rows = [
            compare_metric(metric, _values(current, name, metric), _values(baseline, name, metric), rule)
            for metric, rule in thresholds.items()
        ]
        models.append({
            "model": name,
            "current_id": current.run["models"][name], "baseline_id": baseline.run["models"][name],
            "metrics": [row for row in rows if row],
        })
    # A metric with too few answers fails too, so a broken run cannot pass the check.
    passed = all(row["status"] == "ok" for model in models for row in model["metrics"])
    return {"passed": passed, "current": current.run, "baseline": baseline.run, "models": models}
