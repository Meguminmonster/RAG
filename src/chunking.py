"""Split corpus files into chunks that keep exact character offsets."""
import ast
import re
from pathlib import Path

from pydantic import BaseModel

Span = tuple[int, int]
DefNode = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
DEF_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
HEADING = re.compile(r"#{1,6}\s")


class Chunk(BaseModel):
    """A slice of a file: text == file_content[first:last]."""
    file_path: str
    first_character_index: int
    last_character_index: int  # exclusive, like a Python slice
    text: str


def split_span(text: str, start: int, end: int,
               max_size: int) -> list[Span]:
    """Cut [start, end) in pieces of at most max_size characters.

    Prefers cutting at a blank line, then at a line break.
    """
    spans: list[Span] = []
    pos = start
    while pos < end:
        limit = min(pos + max_size, end)
        if limit < end:
            window = text[pos:limit]
            for sep in ("\n\n", "\n"):
                i = window.rfind(sep)
                if i > max_size // 4:
                    limit = pos + i + len(sep)
                    break
        spans.append((pos, limit))
        pos = limit
    return spans


def markdown_spans(text: str, max_size: int) -> list[Span]:
    """One span per heading section; big sections are split further."""
    cuts = {0, len(text)}
    in_fence = False
    pos = 0
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        elif not in_fence and HEADING.match(line):
            cuts.add(pos)
        pos += len(line) + 1
    bounds = sorted(cuts)
    spans: list[Span] = []
    for a, b in zip(bounds, bounds[1:]):
        spans.extend(split_span(text, a, b, max_size))
    return spans


def line_starts(text: str) -> list[int]:
    """Character offset of the first character of each line."""
    starts = [0]
    for line in text.split("\n")[:-1]:
        starts.append(starts[-1] + len(line) + 1)
    return starts


def node_start(node: DefNode, starts: list[int]) -> int:
    """Offset where a def/class begins, decorators included."""
    lines = [node.lineno] + [d.lineno for d in node.decorator_list]
    return starts[min(lines) - 1]


def cover(nodes: list[DefNode], text: str, starts: list[int],
          start: int, end: int, max_size: int) -> list[Span]:
    """Cut [start, end) where each node starts; open big classes."""
    by_start = {node_start(n, starts): n for n in nodes}
    cuts = sorted({start, end, *by_start})
    spans: list[Span] = []
    for a, b in zip(cuts, cuts[1:]):
        node = by_start.get(a)
        if b - a <= max_size:
            spans.append((a, b))
        elif isinstance(node, ast.ClassDef):
            inner = [n for n in node.body if isinstance(n, DEF_NODES)]
            spans.extend(cover(inner, text, starts, a, b, max_size))
        else:
            spans.extend(split_span(text, a, b, max_size))
    return spans


def python_spans(text: str, max_size: int) -> list[Span]:
    """One span per top-level def/class; plain text if parsing fails."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return split_span(text, 0, len(text), max_size)
    top = [n for n in tree.body if isinstance(n, DEF_NODES)]
    return cover(top, text, line_starts(text), 0, len(text), max_size)


def chunk_file(path: Path, max_size: int) -> list[Chunk]:
    """Chunk one file. The path is kept exactly as given."""
    try:
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError):
        return []
    if path.suffix == ".py":
        spans = python_spans(text, max_size)
    else:
        spans = markdown_spans(text, max_size)
    return [
        Chunk(file_path=path.as_posix(), first_character_index=a,
              last_character_index=b, text=text[a:b])
        for a, b in spans if text[a:b].strip()
    ]
