"""JSON helpers for datasets and results."""
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .models import RagDataset, StudentSearchResults

T = TypeVar("T", bound=BaseModel)


def _load(model: type[T], path: str) -> T:
    """Read and validate a JSON file against a pydantic model."""
    with open(path, encoding="utf-8") as file:
        content = file.read()
    try:
        return model.model_validate_json(content)
    except ValidationError as exc:
        raise ValueError(
            f"{path} is not a valid {model.__name__} file "
            f"({exc.error_count()} error(s))"
        ) from exc


def load_dataset(path: str) -> RagDataset:
    """Load a RagDataset JSON file."""
    return _load(RagDataset, path)


def load_search_results(path: str) -> StudentSearchResults:
    """Load a StudentSearchResults JSON file."""
    return _load(StudentSearchResults, path)


def save_model(model: BaseModel, directory: str, filename: str) -> Path:
    """Write a model as JSON in directory/filename and return the path."""
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / filename
    with target.open("w", encoding="utf-8") as file:
        file.write(model.model_dump_json(indent=2))
    return target
