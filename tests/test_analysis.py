from typing import Any

import pytest

from evallab.analysis import (
    RunData, bootstrap_ci, paired_difference, percentile, recommend, summarize)
from evallab.compare import NotComparable, compare_runs
from evallab.config import load_thresholds
from evallab.report import build_report
from evallab.store import Store

THRESHOLDS = load_thresholds()


def add_run(
    store: Store, run_id: str, accuracy: dict[str, list[float | None]], cost: dict[str, float] | None = None,
    metric: str = "accuracy", latency: float = 1.0, **changes: Any,
) -> RunData:
    """Save a run where each model has the given values. None means the call failed."""
    store.create_run({
        "id": run_id, "status": "done", "is_demo": False, "dataset": "general_qa",
        "dataset_hash": "d1", "prompt": "v1", "prompt_hash": "p1", "judge": "j", "judge_id": "x:j",
        "models": {name: f"x:{name}" for name in accuracy}} | changes)
    for model, values in accuracy.items():
        for i, value in enumerate(values):
            error = "HTTP 500" if value is None else None
            store.save_answer({
                "run_id": run_id, "model": model, "question_id": f"q{i}", "answer": "a",
                "contexts": [], "latency_s": latency, "input_tokens": 10, "output_tokens": 50,
                "cost_usd": (cost or {}).get(model, 0.001), "cached": 0, "error": error})
            if value is not None:
                store.save_score({
                    "run_id": run_id, "model": model, "question_id": f"q{i}", "metric": metric,
                    "value": value, "reason": None, "error": None})
    return RunData(store, run_id)


def test_percentile() -> None:
    assert percentile([4, 1, 3, 2], 50) == 2.5
    assert percentile([1, 2, 3, 4, 5], 100) == 5
    assert percentile([7], 95) == 7


def test_bootstrap_interval() -> None:
    values = [1.0] * 15 + [0.0] * 5
    low, high = bootstrap_ci(values)
    assert low < 0.75 < high
    assert 0.5 <= low <= 0.6 and 0.9 <= high <= 1  # normal theory gives 0.56 to 0.94
    assert bootstrap_ci(values) == (low, high)
    wide, narrow = bootstrap_ci(values), bootstrap_ci(values * 10)
    assert narrow[1] - narrow[0] < wide[1] - wide[0]


def test_paired_difference_uses_only_shared_questions() -> None:
    result = paired_difference({"a": 1, "b": 1, "x": 0}, {"a": 0, "b": 0, "y": 1})
    assert result and result["mean"] == 1 and result["n"] == 2
    assert paired_difference({"a": 1}, {"b": 1}) is None


def test_summary_leaves_out_failed_calls(store: Store) -> None:
    data = add_run(store, "r", {"m": [1, 1, 0, None]}, latency=2.0)
    summary = summarize(data, "m")
    assert summary["metrics"]["accuracy"]["mean"] == pytest.approx(2 / 3)
    assert (summary["answered"], summary["questions"]) == (3, 4)
    assert summary["tokens_per_s"] == 25
    assert summary["cost_per_1k_usd"] == pytest.approx(1)


def pick(store: Store, *args: Any, **kwargs: Any) -> dict[str, Any]:
    data = add_run(store, "r", *args, **kwargs)
    return recommend(data, [summarize(data, m) for m in data.models])


def test_clear_winner_is_chosen_even_if_expensive(store: Store) -> None:
    choice = pick(store, {"good": [1] * 20, "bad": [0] * 15 + [1] * 5}, {"good": 0.9, "bad": 0.1})
    assert choice["model"] == "good" and choice["too_close"] == []


def test_too_close_to_call_picks_the_cheaper_model(store: Store) -> None:
    choice = pick(store, {"a": [1] * 19 + [0], "b": [1] * 18 + [0, 0]}, {"a": 0.9, "b": 0.1})
    assert choice["model"] == "b" and choice["too_close"] == ["a", "b"]
    assert "Too close to call" in build_report(RunData(store, "r"))["markdown"]


def test_model_with_many_failures_is_not_recommended(store: Store) -> None:
    choice = pick(store, {"a": [1] * 5 + [None] * 15, "b": [1, 0] * 10})
    assert choice["model"] == "b" and choice["excluded"] == ["a"]
    empty = pick(store, {"a": [None] * 20})
    assert empty["model"] is None


def status(result: dict[str, Any], metric: str) -> str:
    return next(r["status"] for r in result["models"][0]["metrics"] if r["metric"] == metric)


def test_check_fails_only_beyond_the_threshold(store: Store) -> None:
    base = add_run(store, "base", {"m": [1] * 20})
    same = add_run(store, "same", {"m": [1] * 19 + [0]})  # exactly 0.05 worse
    worse = add_run(store, "worse", {"m": [1] * 18 + [0, 0]})
    assert compare_runs(same, base, THRESHOLDS)["passed"]
    result = compare_runs(worse, base, THRESHOLDS)
    assert not result["passed"] and status(result, "accuracy") == "worse"
    assert compare_runs(base, worse, THRESHOLDS)["passed"]  # better is fine


def test_check_knows_that_a_higher_hallucination_rate_is_worse(store: Store) -> None:
    low = add_run(store, "low", {"m": [0] * 20}, metric="hallucination_rate")
    high = add_run(store, "high", {"m": [1] * 20}, metric="hallucination_rate")
    assert not compare_runs(high, low, THRESHOLDS)["passed"]
    assert compare_runs(low, high, THRESHOLDS)["passed"]


def test_check_covers_latency_and_cost(store: Store) -> None:
    base = add_run(store, "base", {"m": [1] * 20}, {"m": 0.001})
    slow = add_run(store, "slow", {"m": [1] * 20}, {"m": 0.002}, latency=2.0)
    result = compare_runs(slow, base, THRESHOLDS)
    assert status(result, "latency_p95_s") == status(result, "cost_per_1k_usd") == "worse"


def test_check_uses_the_same_questions(store: Store) -> None:
    base = add_run(store, "base", {"m": [1] * 19 + [0]})
    current = add_run(store, "now", {"m": [1] * 19 + [None]})
    row = compare_runs(current, base, THRESHOLDS)["models"][0]["metrics"][0]
    assert (row["baseline"], row["current"], row["n"]) == (1, 1, 19)


def test_a_run_with_too_few_answers_does_not_pass(store: Store) -> None:
    base = add_run(store, "base", {"m": [1] * 4})
    for run_id, values in (("broken", [None] * 4), ("half", [1, 1, None, None])):
        result = compare_runs(add_run(store, run_id, {"m": values}), base, THRESHOLDS)
        assert not result["passed"] and status(result, "accuracy") == "too few"


@pytest.mark.parametrize("change", [
    {"dataset": "rag_support"}, {"dataset_hash": "d2"}, {"judge_id": "x:other"}, {"status": "running"},
    {"models": {"other": "x:other"}},
])
def test_different_setups_are_refused(change: dict[str, Any], store: Store) -> None:
    base = add_run(store, "base", {"m": [1]})
    other = add_run(store, "other", {"m": [1]}, **change)
    with pytest.raises(NotComparable):
        compare_runs(other, base, THRESHOLDS)
