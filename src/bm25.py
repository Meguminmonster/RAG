"""A small Okapi BM25 ranker built on an inverted index."""
import heapq
import math
import pickle
from collections import Counter
from pathlib import Path
from typing import Iterable


class BM25:
    """BM25 index: term -> list of (document id, term frequency)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        """Create an empty index.

        Args:
            k1: Term frequency saturation.
            b: Document length normalization (0 = none, 1 = full).
        """
        self.k1 = k1
        self.b = b
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.norms: list[float] = []

    def fit(self, documents: Iterable[list[str]]) -> None:
        """Build the index from tokenized documents.

        Args:
            documents: One token list per document; the position in
                the iterable is the document id.
        """
        postings: dict[str, list[tuple[int, int]]] = {}
        lengths: list[int] = []
        for doc_id, tokens in enumerate(documents):
            lengths.append(len(tokens))
            for term, freq in Counter(tokens).items():
                postings.setdefault(term, []).append((doc_id, freq))
        avg = sum(lengths) / len(lengths) if lengths else 1.0
        avg = avg or 1.0
        self.postings = postings
        self.norms = [
            1.0 - self.b + self.b * length / avg for length in lengths
        ]

    def search(
        self, query_tokens: list[str], k: int
    ) -> list[tuple[int, float]]:
        """Return the top-k (document id, score) pairs, best first."""
        if k <= 0 or not self.norms:
            return []
        n_docs = len(self.norms)
        scores: dict[int, float] = {}
        for term in set(query_tokens):
            posting = self.postings.get(term)
            if not posting:
                continue
            df = len(posting)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for doc_id, freq in posting:
                denom = freq + self.k1 * self.norms[doc_id]
                gain = idf * freq * (self.k1 + 1.0) / denom
                scores[doc_id] = scores.get(doc_id, 0.0) + gain
        return heapq.nlargest(k, scores.items(), key=lambda item: item[1])

    def save(self, path: Path) -> None:
        """Persist the index with pickle."""
        with path.open("wb") as file:
            pickle.dump(self.__dict__, file, pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> "BM25":
        """Load an index saved with :meth:`save`."""
        with path.open("rb") as file:
            state = pickle.load(file)
        model = cls()
        model.__dict__.update(state)
        return model
