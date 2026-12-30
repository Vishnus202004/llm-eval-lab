"""BM25 keyword retrieval. It uses no model, so it is free and repeatable."""

import math
import re
from collections import Counter
from functools import lru_cache

from .data import Chunk, load_chunks

K1 = 1.5  # how quickly repeats of a word stop adding to the score
B = 0.75  # how strongly long chunks are penalised
STOPWORDS = frozenset(
    "a an and are be by can do does for from get how i if in is it its my of on or "
    "the to what when where which will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOPWORDS]


class BM25:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.counts = [Counter(tokenize(chunk.text)) for chunk in chunks]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.average_length = sum(self.lengths) / len(chunks)
        self.document_frequency = Counter(word for count in self.counts for word in count)

    def _idf(self, word: str) -> float:
        """Rare words count for more than common ones."""
        n = self.document_frequency[word]
        return math.log(1 + (len(self.chunks) - n + 0.5) / (n + 0.5))

    def score(self, query: str, index: int) -> float:
        count, length = self.counts[index], self.lengths[index]
        penalty = K1 * (1 - B + B * length / self.average_length)
        return sum(
            self._idf(word) * count[word] * (K1 + 1) / (count[word] + penalty)
            for word in tokenize(query)
        )

    def search(self, query: str, k: int = 3) -> list[Chunk]:
        order = sorted(range(len(self.chunks)), key=lambda i: self.score(query, i), reverse=True)
        return [self.chunks[i] for i in order[:k]]


@lru_cache
def get_retriever() -> BM25:
    return BM25(load_chunks())
