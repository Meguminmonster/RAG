"""Recall@k, computed like the official moulinette (IoU >= 0.05)."""
from typing import Iterable

from .models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)

IOU_THRESHOLD = 0.05
DEFAULT_KS = (1, 3, 5, 10)


def span_iou(a: MinimalSource, b: MinimalSource) -> float:
    """IoU of two sources (0 if they are in different files)."""
    if a.file_path != b.file_path:
        return 0.0
    inter = (
        min(a.last_character_index, b.last_character_index)
        - max(a.first_character_index, b.first_character_index)
    )
    if inter <= 0:
        return 0.0
    union = (
        (a.last_character_index - a.first_character_index)
        + (b.last_character_index - b.first_character_index)
        - inter
    )
    return inter / union if union > 0 else 0.0


def question_recall(
    retrieved: list[MinimalSource], expected: list[MinimalSource], k: int
) -> float:
    """Share of the expected sources found in the top-k results."""
    if not expected:
        return 0.0
    top = retrieved[:k]
    found = sum(
        1 for ref in expected
        if any(span_iou(src, ref) >= IOU_THRESHOLD for src in top)
    )
    return found / len(expected)


def recall_at_k(
    results: StudentSearchResults,
    dataset: RagDataset,
    ks: Iterable[int] = DEFAULT_KS,
) -> dict[int, float]:
    """Average recall@k over the answered questions of the dataset."""
    truth = {
        q.question_id: q.sources
        for q in dataset.rag_questions
        if isinstance(q, AnsweredQuestion)
    }
    if not truth:
        raise ValueError("The dataset has no answered questions.")
    found = {r.question_id: r.retrieved_sources
             for r in results.search_results}
    scores: dict[int, float] = {}
    for k in ks:
        total = sum(
            question_recall(found.get(qid, []), expected, k)
            for qid, expected in truth.items()
        )
        scores[k] = total / len(truth)
    return scores
