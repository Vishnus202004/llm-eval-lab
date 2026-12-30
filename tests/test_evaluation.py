import json
from collections import Counter

import pytest
from deepeval.metrics import HallucinationMetric
from deepeval.test_case import LLMTestCase

from evallab import data
from evallab.config import Config, ConfigError, ModelConfig
from evallab.judge import Judge, JudgeModel
from evallab.metrics import regex_accuracy, retrieval_scores
from evallab.providers import LLMClient, ProviderError, QuotaExhausted
from evallab.runner import create_run, execute_run
from evallab.store import Store
from evallab.types import Generation


class ScriptedClient(LLMClient):
    """Replies with a fixed list, so a test controls exactly what the judge says."""

    def __init__(self, *replies: str | Exception) -> None:
        self.replies = list(replies)
        self.calls = 0

    def generate(self, model: ModelConfig, prompt: str) -> Generation:
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return Generation(reply, 0.1, 1, 1)


def verdicts(*values: str) -> str:
    return json.dumps({"verdicts": [{"verdict": v, "reason": f"because {v}"} for v in values]})


def make_judge(config: Config, *replies: str | Exception) -> Judge:
    return Judge(ScriptedClient(*replies), config.model("mock-judge"))


def test_installed_deepeval_scores_a_clean_answer_as_one(config: Config) -> None:
    """If a new DeepEval version flips the direction again, this fails."""
    for verdict, expected in (("yes", 1), ("no", 0)):  # yes = agrees with the context
        model = JudgeModel(ScriptedClient(verdicts(verdict)), config.model("mock-judge"))
        metric = HallucinationMetric(model=model, include_reason=False, async_mode=False)
        case = LLMTestCase(input="q", actual_output="a", context=["c"])
        assert metric.measure(case, _show_indicator=False) == expected


def test_hallucination_rate_is_high_when_the_answer_contradicts(config: Config) -> None:
    assert make_judge(config, verdicts("yes")).hallucination_rate("q", "a", ["c"]).value == 0
    bad = make_judge(config, verdicts("no")).hallucination_rate("q", "a", ["c"])
    assert bad.value == 1 and bad.reason == "because no"


def test_scores_and_number_of_judge_calls(config: Config) -> None:
    judge = make_judge(config, json.dumps({"score": 8, "reason": "close"}))
    accuracy = judge.accuracy("q", "a", "r")
    assert (accuracy.value, accuracy.reason, judge.model.client.calls) == (0.8, "close", 1)

    judge = make_judge(config, json.dumps({"statements": ["a", "b"]}), verdicts("yes", "no"))
    assert judge.relevance("q", "a").value == 0.5
    assert judge.model.client.calls == 2

    judge = make_judge(
        config, json.dumps({"truths": ["t"]}), json.dumps({"claims": ["a", "b"]}), verdicts("yes", "no"))
    assert judge.faithfulness("q", "a", ["c"]).value == 0.5
    assert judge.model.client.calls == 3


@pytest.mark.parametrize("reply", ["not json", '{"verdicts": []}', ProviderError("HTTP 500")])
def test_a_failed_judge_call_is_an_error_not_zero(reply: str | Exception, config: Config) -> None:
    score = make_judge(config, reply).hallucination_rate("q", "a", ["c"])
    assert score.value is None and score.error


def test_judge_stops_after_its_quota_is_used_up(config: Config) -> None:
    judge = make_judge(config, QuotaExhausted("daily limit"))
    assert judge.accuracy("q", "a", "r").error
    assert "daily limit" in (judge.accuracy("q", "a", "r").error or "")
    assert judge.model.client.calls == 1


def test_regex_and_retrieval_metrics() -> None:
    question = data.Question("x", "q", "Paris", pattern=r"(?i)\bparis\b")
    assert regex_accuracy(question, "It is PARIS.").value == 1
    assert regex_accuracy(question, "Rome").value == 0
    assert [s.value for s in retrieval_scores(["b"], ["a", "b", "c"])] == [1, 0.5]
    assert [s.value for s in retrieval_scores(["z"], ["a", "b", "c"])] == [0, 0]


@pytest.mark.parametrize("dataset, expected", [
    ("general_qa", {"accuracy": 20, "relevance": 20}),
    ("rag_support", {
        "accuracy": 30, "relevance": 23, "faithfulness": 23, "hallucination_rate": 23,
        "retrieval_recall": 23, "retrieval_mrr": 23}),
])
def test_full_mock_run(dataset: str, expected: dict[str, int], config: Config, store: Store) -> None:
    plan = create_run(config, store, dataset, "v1", ["mock-weak"], "mock-judge")
    status = execute_run(plan, store, LLMClient(store), progress=lambda _: None)
    run, scores = store.get_run(plan.id), store.get_scores(plan.id)
    assert status == "done" and run and run["is_demo"]
    assert run["prompt_hash"] and run["dataset_hash"]
    assert Counter(s["metric"] for s in scores) == expected
    assert {s["value"] for s in scores if s["metric"] == "relevance"} == {0, 1}


class FlakyClient(LLMClient):
    """Fails the second answer, and uses up the daily quota on the fifth."""

    answers = 0

    def generate(self, model: ModelConfig, prompt: str) -> Generation:
        if model.name != "mock-judge":
            self.answers += 1
            if self.answers == 2:
                raise ProviderError("HTTP 500")
            if self.answers == 5:
                raise QuotaExhausted("daily limit")
        return super().generate(model, prompt)


def test_failed_answers_are_saved_as_errors_and_can_be_continued(config: Config, store: Store) -> None:
    client = FlakyClient(store)
    plan = create_run(config, store, "general_qa", "v1", ["mock-good"], "mock-judge")
    assert execute_run(plan, store, client, progress=lambda _: None) == "incomplete"
    answers = store.get_answers(plan.id)
    assert len(answers) == 20 and client.answers == 5  # no calls after the quota error
    assert sum(a["error"] is None for a in answers) == 3
    assert {s["question_id"] for s in store.get_scores(plan.id)} == {"qa-01", "qa-03", "qa-04"}

    again = create_run(config, store, "general_qa", "v1", ["mock-good"], "mock-judge")
    assert execute_run(again, store, LLMClient(store), progress=lambda _: None) == "done"
    assert sum(a["cached"] for a in store.get_answers(again.id)) == 3


def test_a_crash_keeps_finished_results(config: Config, store: Store) -> None:
    class CrashingClient(FlakyClient):
        def generate(self, model: ModelConfig, prompt: str) -> Generation:
            if self.answers == 4:
                raise KeyboardInterrupt
            return super().generate(model, prompt)

    plan = create_run(config, store, "general_qa", "v1", ["mock-good"], "mock-judge")
    with pytest.raises(KeyboardInterrupt):
        execute_run(plan, store, CrashingClient(store), progress=lambda _: None)
    assert store.get_run(plan.id)["status"] == "failed"
    assert len(store.get_answers(plan.id)) == 4


@pytest.mark.parametrize("models, judge", [
    ([], "mock-judge"), (["nope"], "mock-judge"), (["mock-judge"], "mock-judge"),
    (["mock-good"], "mock-weak"), (["gemini"], "mock-judge"),
])
def test_bad_run_settings_are_refused_before_starting(
    models: list[str], judge: str, config: Config, store: Store
) -> None:
    with pytest.raises(ConfigError):
        create_run(config, store, "general_qa", "v1", models, judge)
    assert store.list_runs() == []
