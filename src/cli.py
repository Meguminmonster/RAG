"""Command-line interface (Python Fire) for the RAG pipeline."""
import functools
import sys
from pathlib import Path
from typing import Callable, ParamSpec

from tqdm import tqdm

from .evaluator import DEFAULT_KS, recall_at_k
from .indexer import (
    DEFAULT_INDEX_DIR,
    DEFAULT_MAX_CHUNK_SIZE,
    DEFAULT_RAW_DIR,
    build_index,
)
from .io_utils import (
    load_dataset,
    load_search_results,
    save_model,
)
from .models import (
    MinimalAnswer,
    MinimalSearchResults,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from .retriever import Retriever

P = ParamSpec("P")
DEFAULT_SEARCH_DIR = "data/output/search_results"
DEFAULT_ANSWER_DIR = "data/output/search_results_and_answer"


def guarded(func: Callable[P, None]) -> Callable[P, None]:
    """Turn any error into a clean message instead of a traceback."""
    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
        try:
            func(*args, **kwargs)
        except KeyboardInterrupt:
            print("Interrupted.", file=sys.stderr)
            sys.exit(130)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
    return wrapper


def _check_k(k: object) -> int:
    """Validate that k is a positive integer."""
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    return k


def _check_query(query: object) -> str:
    """Validate that the query is not empty."""
    text = str(query).strip()
    if not text:
        raise ValueError("The query is empty")
    return text


class RagCLI:
    """RAG pipeline over the vLLM codebase."""

    @guarded
    def index(
        self,
        max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
        raw_dir: str = DEFAULT_RAW_DIR,
        index_dir: str = DEFAULT_INDEX_DIR,
    ) -> None:
        """Ingest raw_dir and build the index under index_dir."""
        total = build_index(raw_dir, index_dir, max_chunk_size)
        print(f"Ingestion complete! Indexed {total} chunks under {index_dir}/")

    @guarded
    def search(
        self,
        query: str,
        k: int = 10,
        index_dir: str = DEFAULT_INDEX_DIR,
    ) -> None:
        """Print the top-k sources for a single query."""
        text, top = _check_query(query), _check_k(k)
        sources = Retriever(index_dir).search(text, top)
        if not sources:
            print("No results found.")
        for src in sources:
            print(
                f"{src.file_path} "
                f"[{src.first_character_index}:{src.last_character_index}]"
            )

    @guarded
    def search_dataset(
        self,
        dataset_path: str,
        k: int = 10,
        save_directory: str = DEFAULT_SEARCH_DIR,
        index_dir: str = DEFAULT_INDEX_DIR,
    ) -> None:
        """Search every question of a dataset and save the results."""
        top = _check_k(k)
        dataset = load_dataset(dataset_path)
        retriever = Retriever(index_dir)
        results = [
            MinimalSearchResults(
                question_id=q.question_id,
                question=q.question,
                retrieved_sources=retriever.search(q.question, top),
            )
            for q in tqdm(
                dataset.rag_questions, desc="Searching", unit="question"
            )
        ]
        target = save_model(
            StudentSearchResults(search_results=results, k=top),
            save_directory,
            Path(dataset_path).name,
        )
        print(f"Saved student_search_results to {target}")

    @guarded
    def answer(
        self,
        query: str,
        k: int = 10,
        index_dir: str = DEFAULT_INDEX_DIR,
    ) -> None:
        """Answer a single query using the retrieved context."""
        from .generator import Generator

        text, top = _check_query(query), _check_k(k)
        sources = Retriever(index_dir).search(text, top)
        print(Generator().answer(text, sources))

    @guarded
    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = DEFAULT_ANSWER_DIR,
    ) -> None:
        """Generate answers for a saved StudentSearchResults file."""
        from .generator import Generator

        data = load_search_results(student_search_results_path)
        print(f"Loaded {len(data.search_results)} questions")
        generator = Generator()
        answers: list[MinimalAnswer] = []
        for item in tqdm(data.search_results, desc="Answering", unit="q"):
            try:
                text = generator.answer(item.question, item.retrieved_sources)
            except (RuntimeError, ValueError, OSError) as exc:
                tqdm.write(f"Warning: {item.question_id}: {exc}")
                text = ""
            answers.append(MinimalAnswer(**item.model_dump(), answer=text))
        target = save_model(
            StudentSearchResultsAndAnswer(search_results=answers, k=data.k),
            save_directory,
            Path(student_search_results_path).name,
        )
        print(f"Saved student_search_results_and_answer to {target}")

    @guarded
    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """Print recall@k against a ground-truth dataset."""
        results = load_search_results(student_search_results_path)
        dataset = load_dataset(dataset_path)
        ks = [k for k in DEFAULT_KS if k <= results.k] or [results.k]
        scores = recall_at_k(results, dataset, ks)
        print("Evaluation Results")
        print("=" * 40)
        print("  ".join(f"Recall@{k}: {v:.3f}" for k, v in scores.items()))
