"""Builds Promptfoo test cases from our datasets, so there is one source of truth."""

from pathlib import Path
from typing import Any

from evallab.data import format_context, load_questions
from evallab.retrieval import get_retriever

JUDGE = f"file://{(Path(__file__).parent / 'judge.py').as_posix()}"


def general_qa() -> list[dict[str, Any]]:
    return [
        {"description": q.id, "vars": {"question": q.question},
         "assert": [{"type": "python", "value": f"bool(__import__('re').search({q.pattern!r}, output))"}]}
        for q in load_questions("general_qa")
    ]


def rag_support() -> list[dict[str, Any]]:
    return [
        {"description": q.id,
         "vars": {
             "question": q.question, "reference": q.reference,
             "context": format_context(get_retriever().search(q.question))},
         "assert": [{"type": "python", "value": JUDGE}]}
        for q in load_questions("rag_support")
    ]
