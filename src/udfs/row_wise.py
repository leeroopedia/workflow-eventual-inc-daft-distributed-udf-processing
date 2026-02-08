"""Row-wise UDFs using @daft.func.

Row-wise UDFs process one row at a time. They receive individual Python values
as arguments and return a single value. Daft infers the return type from the
function's type annotations.

These are the simplest UDFs to write and are suitable for:
- Simple per-row transformations
- Logic that doesn't benefit from vectorization
- Functions where readability is more important than throughput
"""

import hashlib
import re
import logging

import daft

logger = logging.getLogger(__name__)


@daft.func
def normalize_text(text: str) -> str:
    """Normalize a text string by lowercasing, stripping whitespace, and removing special characters.

    Args:
        text: Raw input text string.

    Returns:
        Cleaned and normalized text string.

    Example:
        >>> df = daft.from_pydict({"text": ["  Hello, World!  ", "FOO bar"]})
        >>> df = df.with_column("clean", normalize_text(df["text"]))
        >>> df.collect()
    """
    if text is None:
        return ""
    text = text.strip().lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


@daft.func
def categorize_value(value: float) -> str:
    """Categorize a numeric value into bins.

    Args:
        value: Numeric value to categorize.

    Returns:
        Category label: "low", "medium", "high", or "very_high".

    Example:
        >>> df = daft.from_pydict({"score": [0.1, 0.5, 0.8, 0.95]})
        >>> df = df.with_column("category", categorize_value(df["score"]))
        >>> df.collect()
    """
    if value is None:
        return "unknown"
    if value < 0.25:
        return "low"
    elif value < 0.5:
        return "medium"
    elif value < 0.75:
        return "high"
    else:
        return "very_high"


@daft.func
def compute_hash(text: str) -> str:
    """Compute a SHA-256 hash of the input text.

    Useful for deduplication, fingerprinting, or generating deterministic IDs.

    Args:
        text: Input text to hash.

    Returns:
        Hex-encoded SHA-256 hash string.

    Example:
        >>> df = daft.from_pydict({"text": ["hello", "world"]})
        >>> df = df.with_column("hash", compute_hash(df["text"]))
        >>> df.collect()
    """
    if text is None:
        return ""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
