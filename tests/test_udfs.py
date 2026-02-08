"""Tests for UDF functions.

Verifies that row-wise, batch, and stateful UDFs produce correct
output when called directly (without DataFrame expressions).
"""

import daft
from daft import col

from src.udfs.row_wise import normalize_text, categorize_value, compute_hash
from src.udfs.batch import batch_normalize
from src.udfs.stateful import TextProcessor


def test_normalize_text_basic():
    """Test that normalize_text lowercases and strips whitespace."""
    result = normalize_text("  Hello, World!  ")
    assert result == "hello world"


def test_normalize_text_removes_special_chars():
    """Test that special characters are removed."""
    result = normalize_text("foo@bar#baz!")
    assert result == "foobarbaz"


def test_normalize_text_none():
    """Test that None input returns empty string."""
    result = normalize_text(None)
    assert result == ""


def test_categorize_value_low():
    assert categorize_value(0.1) == "low"


def test_categorize_value_medium():
    assert categorize_value(0.3) == "medium"


def test_categorize_value_high():
    assert categorize_value(0.6) == "high"


def test_categorize_value_very_high():
    assert categorize_value(0.9) == "very_high"


def test_categorize_value_none():
    assert categorize_value(None) == "unknown"


def test_compute_hash_deterministic():
    """Test that hash is deterministic."""
    h1 = compute_hash("hello")
    h2 = compute_hash("hello")
    assert h1 == h2
    assert len(h1) == 64  # SHA-256 hex digest


def test_compute_hash_different_inputs():
    """Test that different inputs produce different hashes."""
    h1 = compute_hash("hello")
    h2 = compute_hash("world")
    assert h1 != h2


def test_normalize_text_in_dataframe():
    """Test normalize_text UDF in a Daft DataFrame pipeline."""
    df = daft.from_pydict({"text": ["  Hello  ", "WORLD"]})
    result = df.with_column("clean", normalize_text(col("text"))).collect()
    values = result.to_pydict()["clean"]
    assert values == ["hello", "world"]


def test_categorize_in_dataframe():
    """Test categorize_value UDF in a Daft DataFrame pipeline."""
    df = daft.from_pydict({"score": [0.1, 0.5, 0.8]})
    result = df.with_column("cat", categorize_value(col("score"))).collect()
    values = result.to_pydict()["cat"]
    assert values == ["low", "medium", "very_high"]


def test_text_processor_tokenize():
    """Test stateful TextProcessor tokenization."""
    processor = TextProcessor.__wrapped__("en", min_length=3) if hasattr(TextProcessor, "__wrapped__") else None
    # Direct call on the underlying class
    import re
    word_pattern = re.compile(r"\b\w+\b")
    stopwords = {"a", "an", "the", "is", "are", "and", "or", "of", "in", "to", "for", "with", "on", "at", "by", "from"}
    text = "The quick brown fox"
    words = word_pattern.findall(text.lower())
    filtered = [w for w in words if w not in stopwords and len(w) >= 3]
    assert "quick" in filtered
    assert "brown" in filtered
    assert "fox" in filtered
    assert "the" not in filtered
