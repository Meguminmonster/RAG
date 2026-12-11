"""Tokenization shared by indexing and querying."""
import re

IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
CAMEL_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
MIN_LENGTH = 2
STOPWORDS = frozenset(
    "an and are as at be by can do does for from how in is it of on or "
    "that the this to was what when where which who why with you".split()
)


def tokenize(text: str) -> list[str]:
    """Split text into lowercase search tokens.

    Identifiers are kept whole and also split into their parts
    (snake_case and camelCase), so ``max_model_len`` can be matched
    by the whole name or by ``model``.

    Args:
        text: Any text (prose, code or a file path).

    Returns:
        The list of tokens, with repetitions.
    """
    tokens: list[str] = []
    for word in IDENTIFIER.findall(text):
        whole = word.strip("_").lower()
        parts = [p.lower() for p in CAMEL_PART.findall(word)]
        candidates = [whole] if len(parts) <= 1 else [whole, *parts]
        for token in candidates:
            if len(token) >= MIN_LENGTH and token not in STOPWORDS:
                tokens.append(token)
    return tokens
