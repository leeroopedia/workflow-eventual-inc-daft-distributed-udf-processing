"""Stateful class-based UDFs using @daft.cls.

Class-based UDFs allow expensive one-time initialization (model loading,
connection setup) to be amortized across many rows. The __init__ method
runs once per worker, and methods decorated with @daft.method are invoked
per row or per batch.

Use @daft.cls when:
- You need to load an ML model for inference
- You need to establish a database or API connection
- You have initialization that should happen once, not per-row
- You need GPU resources (specify gpus= parameter)
"""

import logging
import re
from typing import Iterator

import daft
from daft import DataType

logger = logging.getLogger(__name__)


@daft.cls
class TextProcessor:
    """A stateful UDF that initializes text processing resources once and reuses them.

    This demonstrates the @daft.cls pattern where __init__ performs expensive setup
    (compiling regex patterns, loading vocabularies, etc.) and methods process data
    using those initialized resources.

    In a real-world scenario, __init__ might load an ML model, establish a database
    connection, or initialize an API client.

    Args:
        language: Language code for processing rules (default: "en").
        min_length: Minimum token length to keep (default: 2).

    Example:
        >>> processor = TextProcessor("en", min_length=2)
        >>> df = daft.from_pydict({"text": ["Hello world!", "Daft is great"]})
        >>> df = df.with_column("tokens", processor.tokenize(df["text"]))
        >>> df.collect()
    """

    def __init__(self, language: str = "en", min_length: int = 2):
        logger.info("Initializing TextProcessor (language=%s, min_length=%d)", language, min_length)
        self.language = language
        self.min_length = min_length
        # Compile regex patterns once during initialization
        self._word_pattern = re.compile(r"\b\w+\b")
        self._stopwords = self._load_stopwords(language)
        logger.info("TextProcessor initialized with %d stopwords", len(self._stopwords))

    def _load_stopwords(self, language: str) -> set[str]:
        """Load stopwords for the given language."""
        # Minimal built-in stopword list for demonstration
        stopwords_map = {
            "en": {"a", "an", "the", "is", "are", "was", "were", "be", "been",
                   "being", "have", "has", "had", "do", "does", "did", "will",
                   "would", "could", "should", "may", "might", "can", "shall",
                   "of", "in", "to", "for", "with", "on", "at", "by", "from",
                   "and", "or", "but", "not", "no", "it", "its", "this", "that"},
        }
        return stopwords_map.get(language, set())

    def tokenize(self, text: str) -> list[str]:
        """Tokenize text into a list of cleaned, filtered tokens.

        Splits text into words, lowercases them, removes stopwords,
        and filters by minimum length.

        Args:
            text: Input text string.

        Returns:
            List of filtered token strings.
        """
        if text is None:
            return []
        words = self._word_pattern.findall(text.lower())
        return [
            w for w in words
            if w not in self._stopwords and len(w) >= self.min_length
        ]

    def count_tokens(self, text: str) -> int:
        """Count the number of meaningful tokens in the text.

        Args:
            text: Input text string.

        Returns:
            Number of tokens after filtering.
        """
        return len(self.tokenize(text))

    def extract_keywords(self, text: str) -> Iterator[str]:
        """Extract keywords from text as a generator UDF (1 row in, N rows out).

        Each keyword is yielded as a separate row, which Daft explodes into
        multiple output rows.

        Args:
            text: Input text string.

        Yields:
            Individual keyword strings.
        """
        for token in self.tokenize(text):
            yield token
