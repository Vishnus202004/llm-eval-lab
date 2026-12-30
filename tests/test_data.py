import re

import pytest

from evallab import data
from evallab.config import ConfigError
from evallab.retrieval import BM25, get_retriever


def test_general_qa_patterns_match_their_reference() -> None:
    questions = data.load_questions("general_qa")
    assert len(questions) == 20
    for q in questions:
        assert re.search(q.pattern, q.reference), q.id


@pytest.mark.parametrize("answer", ["O(log n)", "$O(\\log n)$", "O(log2 n)", "O(log(n))", "logarithmic time"])
def test_log_pattern_accepts_common_spellings(answer: str) -> None:
    question = next(q for q in data.load_questions("general_qa") if "binary search" in q.question)
    assert re.search(question.pattern, answer)
    assert not re.search(question.pattern, "O(n)")


def test_rag_labels_point_to_real_chunks() -> None:
    questions = data.load_questions("rag_support")
    chunk_ids = {chunk.id for chunk in data.load_chunks()}
    assert len(questions) == 30
    assert sum(not q.answerable for q in questions) == 7
    for q in questions:
        assert bool(q.gold_chunks) == q.answerable, q.id
        assert set(q.gold_chunks) <= chunk_ids, q.id


def test_hash_changes_with_the_content(monkeypatch: pytest.MonkeyPatch) -> None:
    before = data.dataset_hash("rag_support")
    assert before == data.dataset_hash("rag_support")
    monkeypatch.setattr(data, "load_chunks", lambda: [data.Chunk("x#y", "changed")])
    assert data.dataset_hash("rag_support") != before


def test_every_prompt_renders_fully() -> None:
    for dataset in data.dataset_names():
        hashes = set()
        for version in data.prompt_versions(dataset):
            template, prompt_hash = data.load_prompt(dataset, version)
            text = data.render_prompt(template, "Why?", [data.Chunk("a#b", "Because.")])
            assert "Why?" in text and "{{" not in text
            assert ("Because." in text) == data.is_rag(dataset)
            hashes.add(prompt_hash)
        assert len(hashes) == 2


def test_unknown_names_are_refused() -> None:
    with pytest.raises(ConfigError):
        data.load_questions("nope")
    with pytest.raises(ConfigError):
        data.load_prompt("general_qa", "../../.env")


def test_bm25_prefers_rare_words_and_returns_three() -> None:
    chunks = [data.Chunk(str(i), text) for i, text in enumerate(
        ["device device manual", "device warranty", "device colours", "device app"])]
    results = BM25(chunks).search("device warranty")
    assert results[0].id == "1" and len(results) == 3


def test_retriever_finds_most_labelled_chunks() -> None:
    questions = [q for q in data.load_questions("rag_support") if q.answerable]
    hits = [q.gold_chunks[0] in [c.id for c in get_retriever().search(q.question)] for q in questions]
    assert sum(hits) / len(hits) >= 0.6
