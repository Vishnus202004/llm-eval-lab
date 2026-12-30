"""What we measure, and the metrics that need no LLM. LLM-judged ones are in judge.py."""

import re
from dataclasses import dataclass

from .data import Question


@dataclass(frozen=True)
class Metric:
    label: str
    higher_is_better: bool = True


METRICS = {
    "accuracy": Metric("Accuracy"),
    "relevance": Metric("Relevance"),
    "faithfulness": Metric("Faithfulness"),
    "hallucination_rate": Metric("Hallucination rate", higher_is_better=False),
    "retrieval_recall": Metric("Retrieval recall@3"),
    "retrieval_mrr": Metric("Retrieval MRR"),
}


@dataclass(frozen=True)
class Score:
    metric: str
    value: float | None  # None when scoring failed. Never 0.
    reason: str | None = None
    error: str | None = None


def regex_accuracy(question: Question, answer: str) -> Score:
    matched = re.search(question.pattern or "", answer) is not None
    return Score("accuracy", float(matched), f"pattern: {question.pattern}")


def retrieval_scores(gold: list[str], retrieved: list[str]) -> list[Score]:
    """Recall: share of labelled chunks found. MRR: 1 / rank of the first one found."""
    found = [chunk_id for chunk_id in gold if chunk_id in retrieved]
    ranks = [rank for rank, chunk_id in enumerate(retrieved, 1) if chunk_id in gold]
    return [
        Score("retrieval_recall", len(found) / len(gold)),
        Score("retrieval_mrr", 1 / ranks[0] if ranks else 0.0),
    ]
