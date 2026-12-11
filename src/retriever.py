"""Query the index and return source locations."""
from .chunking import Chunk
from .indexer import DEFAULT_INDEX_DIR, load_index
from .models import MinimalSource
from .tokenizer import tokenize


class Retriever:
    """Top-k lexical retrieval over the saved index."""

    def __init__(self, index_dir: str = DEFAULT_INDEX_DIR) -> None:
        """Load the index from index_dir."""
        self.bm25, self.chunks = load_index(index_dir)

    def search_chunks(self, query: str, k: int) -> list[Chunk]:
        """Return the k best chunks for a query (empty if no match)."""
        tokens = tokenize(query)
        if k <= 0 or not tokens:
            return []
        return [self.chunks[i] for i, _ in self.bm25.search(tokens, k)]

    def search(self, query: str, k: int) -> list[MinimalSource]:
        """Return the k best source locations for a query."""
        return [
            MinimalSource(
                file_path=chunk.file_path,
                first_character_index=chunk.first_character_index,
                last_character_index=chunk.last_character_index,
            )
            for chunk in self.search_chunks(query, k)
        ]
