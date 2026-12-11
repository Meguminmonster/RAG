"""Build and load the on-disk index (chunks + BM25 statistics)."""
import json
from pathlib import Path

from tqdm import tqdm

from .bm25 import BM25
from .chunking import Chunk, chunk_file
from .tokenizer import tokenize

DEFAULT_RAW_DIR = "data/raw"
DEFAULT_INDEX_DIR = "data/processed"
DEFAULT_MAX_CHUNK_SIZE = 2000
EXTENSIONS = {".py", ".md", ".rst", ".txt"}
SKIP_DIRS = {".git", "__pycache__", "node_modules"}
CHUNKS_FILE = "chunks.json"
BM25_FILE = "bm25.pkl"


def _project_relative(path: Path) -> Path:
    """Make an absolute path relative to the working directory."""
    if path.is_absolute():
        try:
            return path.relative_to(Path.cwd())
        except ValueError:
            return path
    return path


def list_files(root: Path) -> list[Path]:
    """List the indexable files under root (paths kept as given)."""
    return sorted(
        path for path in root.rglob("*")
        if path.is_file()
        and path.suffix in EXTENSIONS
        and not SKIP_DIRS.intersection(path.parts)
    )


def chunk_tokens(chunk: Chunk) -> list[str]:
    """Tokens of a chunk: the words of its path plus its text."""
    return tokenize(chunk.file_path) + tokenize(chunk.text)


def build_index(
    raw_dir: str = DEFAULT_RAW_DIR,
    index_dir: str = DEFAULT_INDEX_DIR,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
) -> int:
    """Chunk the corpus, build the BM25 index and save it.

    Args:
        raw_dir: Corpus directory (relative to the project root).
        index_dir: Where the index is written.
        max_chunk_size: Maximum characters per chunk (1 to 2000).

    Returns:
        The number of chunks indexed.
    """
    if not 1 <= max_chunk_size <= DEFAULT_MAX_CHUNK_SIZE:
        raise ValueError(
            f"max_chunk_size must be between 1 and {DEFAULT_MAX_CHUNK_SIZE}"
        )
    root = _project_relative(Path(raw_dir))
    if not root.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {raw_dir}")

    chunks: list[Chunk] = []
    for path in tqdm(list_files(root), desc="Chunking", unit="file"):
        chunks.extend(chunk_file(path, max_chunk_size))
    if not chunks:
        raise ValueError(f"No indexable files found in {raw_dir}")

    bm25 = BM25()
    bm25.fit(
        tqdm(
            (chunk_tokens(chunk) for chunk in chunks),
            total=len(chunks), desc="Tokenizing", unit="chunk",
        )
    )

    out_dir = Path(index_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / CHUNKS_FILE).open("w", encoding="utf-8") as file:
        json.dump([chunk.model_dump() for chunk in chunks], file)
    bm25.save(out_dir / BM25_FILE)
    return len(chunks)


def load_index(index_dir: str = DEFAULT_INDEX_DIR) -> tuple[BM25, list[Chunk]]:
    """Load the BM25 index and the chunks saved by :func:`build_index`."""
    base = Path(index_dir)
    chunks_path = base / CHUNKS_FILE
    bm25_path = base / BM25_FILE
    if not chunks_path.is_file() or not bm25_path.is_file():
        raise FileNotFoundError(
            f"No index found in {index_dir}. Run the 'index' command first."
        )
    with chunks_path.open(encoding="utf-8") as file:
        chunks = [Chunk.model_validate(item) for item in json.load(file)]
    bm25 = BM25.load(bm25_path)
    if len(bm25.norms) != len(chunks):
        raise ValueError("The index is corrupted. Run 'index' again.")
    return bm25, chunks
