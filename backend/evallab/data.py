"""Datasets, document chunks, prompts and their hashes."""

import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from .config import ROOT, ConfigError

# Which folder in prompts/ belongs to each dataset.
PROMPT_FOLDERS = {"general_qa": "qa", "rag_support": "rag"}


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    reference: str
    pattern: str | None = None  # general_qa: regex that a correct answer matches
    gold_chunks: list[str] = field(default_factory=list)  # rag_support: where the answer is
    answerable: bool = True


@dataclass(frozen=True)
class Chunk:
    id: str  # file#heading, for example "orders#returns"
    text: str


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def is_rag(dataset: str) -> bool:
    return PROMPT_FOLDERS.get(dataset) == "rag"


def dataset_names() -> list[str]:
    return list(PROMPT_FOLDERS)


def _check_dataset(dataset: str) -> None:
    if dataset not in PROMPT_FOLDERS:
        raise ConfigError(f"Unknown dataset '{dataset}'. Known: {', '.join(PROMPT_FOLDERS)}")


@lru_cache
def load_questions(dataset: str) -> list[Question]:
    _check_dataset(dataset)
    text = (ROOT / "datasets" / f"{dataset}.jsonl").read_text(encoding="utf-8")
    return [Question(**json.loads(line)) for line in text.splitlines() if line.strip()]


@lru_cache
def load_chunks() -> list[Chunk]:
    """Split every corpus file at its '## ' headings. One section is one chunk."""
    chunks = []
    for path in sorted((ROOT / "datasets" / "corpus").glob("*.md")):
        title, *sections = path.read_text(encoding="utf-8").split("\n## ")
        title = title.strip("# \n")
        for section in sections:
            heading, body = section.split("\n", 1)
            slug = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
            text = f"{title} - {heading}\n{body.strip()}"
            chunks.append(Chunk(f"{path.stem}#{slug}", text))
    return chunks


def dataset_hash(dataset: str) -> str:
    """Changes when a question, an answer or, for RAG, a document changes."""
    content = [repr(q) for q in load_questions(dataset)]
    if is_rag(dataset):
        content += [repr(c) for c in load_chunks()]
    return _short_hash("\n".join(content))


def prompt_versions(dataset: str) -> list[str]:
    _check_dataset(dataset)
    folder = ROOT / "prompts" / PROMPT_FOLDERS[dataset]
    return sorted(path.stem for path in folder.glob("*.txt"))


def load_prompt(dataset: str, version: str) -> tuple[str, str]:
    """Return the template and its hash."""
    if version not in prompt_versions(dataset):
        raise ConfigError(f"No prompt '{version}' for {dataset}. Known: {prompt_versions(dataset)}")
    path = ROOT / "prompts" / PROMPT_FOLDERS[dataset] / f"{version}.txt"
    template = path.read_text(encoding="utf-8")
    return template, _short_hash(template)


def format_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(chunk.text for chunk in chunks)


def render_prompt(template: str, question: str, chunks: list[Chunk]) -> str:
    return template.replace("{{context}}", format_context(chunks)).replace("{{question}}", question)


def find_question(prompt: str) -> Question | None:
    """Used by the mock models to look up which question a prompt asks."""
    for name in dataset_names():
        for question in load_questions(name):
            if question.question in prompt:
                return question
    return None
