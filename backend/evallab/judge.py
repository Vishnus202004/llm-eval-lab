"""LLM-judged metrics, using DeepEval with our own client as the judge model.

To keep judge calls low, every metric runs synchronously, G-Eval gets fixed
steps (so it does not spend a call writing them), and DeepEval's extra
"write a reason" call is off. Calls per question: accuracy 1, relevance 2,
faithfulness 3, hallucination 1.
"""

import json
import os
from typing import Any

# DeepEval reads these when it is imported.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("DEEPEVAL_DISABLE_DOTENV", "1")

from deepeval.metrics import (  # noqa: E402
    AnswerRelevancyMetric,
    BaseMetric,
    FaithfulnessMetric,
    GEval,
    HallucinationMetric,
)
from deepeval.models import DeepEvalBaseLLM  # noqa: E402
from deepeval.test_case import LLMTestCase, SingleTurnParams  # noqa: E402

from .config import ModelConfig  # noqa: E402
from .metrics import Score  # noqa: E402
from .providers import LLMClient, ModelUnavailable  # noqa: E402

ACCURACY_STEPS = [
    "Compare the facts in 'actual output' with the facts in 'expected output'.",
    "Give a low score if a number, condition or yes/no answer contradicts the expected output.",
    "Give a low score if a fact needed to answer the 'input' is missing.",
    "If the expected output says the documents do not cover the question, give a high score only "
    "if the actual output also says it cannot answer. Give a low score if it states an answer.",
    "Ignore differences in wording, length and extra correct detail.",
]


class JudgeModel(DeepEvalBaseLLM):
    """Lets DeepEval call our generate(), with its cache, retries and rate limit."""

    def __init__(self, client: LLMClient, config: ModelConfig) -> None:
        self.client = client
        self.config = config
        super().__init__(config.model_id)

    def load_model(self) -> "JudgeModel":
        return self

    def generate(self, prompt: str, schema: Any = None) -> str:
        if schema is not None:
            shape = json.dumps(schema.model_json_schema())
            prompt += f"\n\nReturn only JSON that matches this JSON schema:\n{shape}"
        return self.client.generate(self.config, prompt).text

    async def a_generate(self, prompt: str, schema: Any = None) -> str:
        return self.generate(prompt, schema)

    def get_model_name(self) -> str:
        return self.config.full_id


class Judge:
    def __init__(self, client: LLMClient, config: ModelConfig) -> None:
        self.model = JudgeModel(client, config)
        self.unavailable: str | None = None  # set once the judge's quota is used up

    def _measure(self, name: str, metric: BaseMetric, case: LLMTestCase) -> Score:
        """Run one metric. Any failure becomes an error, never a score."""
        if self.unavailable:
            return Score(name, None, error=self.unavailable)
        try:
            value = metric.measure(case, _show_indicator=False)
            verdicts = getattr(metric, "verdicts", None)
            if verdicts == []:
                # DeepEval scores an empty list as 1, which would hide a bad judge reply.
                raise ValueError("the judge returned no verdicts")
        except ModelUnavailable as error:
            self.unavailable = f"judge unavailable: {error}"
            return Score(name, None, error=self.unavailable)
        except Exception as error:  # DeepEval raises many types on bad judge output
            return Score(name, None, error=f"{type(error).__name__}: {error}"[:500])
        return Score(name, value, metric.reason or _failed_verdicts(verdicts))

    def accuracy(self, question: str, answer: str, reference: str) -> Score:
        metric = GEval(
            name="Accuracy",
            evaluation_steps=ACCURACY_STEPS,
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            model=self.model,
            async_mode=False,
        )
        case = LLMTestCase(input=question, actual_output=answer, expected_output=reference)
        return self._measure("accuracy", metric, case)

    def relevance(self, question: str, answer: str) -> Score:
        metric = AnswerRelevancyMetric(model=self.model, include_reason=False, async_mode=False)
        return self._measure("relevance", metric, LLMTestCase(input=question, actual_output=answer))

    def faithfulness(self, question: str, answer: str, retrieved: list[str]) -> Score:
        """Does the answer contradict the chunks the model was given?"""
        metric = FaithfulnessMetric(model=self.model, include_reason=False, async_mode=False)
        case = LLMTestCase(input=question, actual_output=answer, retrieval_context=retrieved)
        return self._measure("faithfulness", metric, case)

    def hallucination_rate(self, question: str, answer: str, truth: list[str]) -> Score:
        """Does the answer contradict the labelled chunk, which holds the true answer?

        Since DeepEval 4.3 the score is 1 when clean, so the rate is 1 minus the score.
        """
        metric = HallucinationMetric(model=self.model, include_reason=False, async_mode=False)
        case = LLMTestCase(input=question, actual_output=answer, context=truth)
        score = self._measure("hallucination_rate", metric, case)
        if score.value is None:
            return score
        return Score(score.metric, 1 - score.value, score.reason)


def _failed_verdicts(verdicts: list[Any] | None) -> str | None:
    """The judge's own reasons for each 'no', which cost no extra call."""
    reasons = [v.reason for v in verdicts or [] if v and v.reason and str(v.verdict) != "yes"]
    return " ".join(reasons) or None
