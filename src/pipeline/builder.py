"""Pipeline builder for constructing UDF processing pipelines.

The PipelineBuilder provides a fluent interface for reading data, applying UDFs,
filtering, and selecting columns. All operations are lazy until explicitly collected
or written to storage.
"""

import logging
from pathlib import Path
from typing import Any

import daft
from daft import DataFrame, col

from src.udfs.row_wise import normalize_text, categorize_value, compute_hash
from src.udfs.batch import batch_normalize
from src.udfs.stateful import TextProcessor

logger = logging.getLogger(__name__)


class PipelineBuilder:
    """Builds a Daft DataFrame pipeline with UDF transformations.

    Provides methods to read data, apply various UDFs, filter results,
    and write output. The pipeline is fully lazy until a terminal action
    (collect, write, show) is called.

    Args:
        config: Pipeline configuration dictionary (from YAML config).

    Example:
        >>> builder = PipelineBuilder(config)
        >>> df = (
        ...     builder
        ...     .read_data("data/input.csv")
        ...     .apply_text_normalization("text_column")
        ...     .apply_categorization("score_column")
        ...     .build()
        ... )
        >>> df.show()
    """

    def __init__(self, config: dict[str, Any] | None = None):
        self._config = config or {}
        self._df: DataFrame | None = None
        self._text_processor: TextProcessor | None = None
        logger.info("PipelineBuilder initialized")

    def read_csv(self, path: str) -> "PipelineBuilder":
        """Read data from a CSV file.

        Args:
            path: Path to the CSV file (local, s3://, or gs://).

        Returns:
            Self for method chaining.
        """
        logger.info("Reading CSV from: %s", path)
        self._df = daft.read_csv(path)
        return self

    def read_parquet(self, path: str) -> "PipelineBuilder":
        """Read data from a Parquet file.

        Args:
            path: Path to the Parquet file (local, s3://, or gs://).

        Returns:
            Self for method chaining.
        """
        logger.info("Reading Parquet from: %s", path)
        self._df = daft.read_parquet(path)
        return self

    def read_data(self, path: str, format: str | None = None) -> "PipelineBuilder":
        """Read data from a file, auto-detecting format from extension.

        Args:
            path: Path to the data file.
            format: Explicit format ("csv" or "parquet"). If None, detected from extension.

        Returns:
            Self for method chaining.
        """
        if format is None:
            format = Path(path).suffix.lstrip(".").lower()
            if format in ("pq", "parquet"):
                format = "parquet"

        if format == "csv":
            return self.read_csv(path)
        elif format == "parquet":
            return self.read_parquet(path)
        else:
            raise ValueError(f"Unsupported data format: {format}. Use 'csv' or 'parquet'.")

    def apply_text_normalization(self, column: str, output_column: str = "normalized_text") -> "PipelineBuilder":
        """Apply row-wise text normalization UDF.

        Args:
            column: Name of the input text column.
            output_column: Name for the output column.

        Returns:
            Self for method chaining.
        """
        self._ensure_dataframe()
        logger.info("Applying text normalization: %s -> %s", column, output_column)
        self._df = self._df.with_column(output_column, normalize_text(col(column)))
        return self

    def apply_batch_normalization(self, column: str, output_column: str = "batch_normalized") -> "PipelineBuilder":
        """Apply batch text normalization UDF (more efficient for large datasets).

        Args:
            column: Name of the input text column.
            output_column: Name for the output column.

        Returns:
            Self for method chaining.
        """
        self._ensure_dataframe()
        logger.info("Applying batch normalization: %s -> %s", column, output_column)
        self._df = self._df.with_column(output_column, batch_normalize(col(column)))
        return self

    def apply_categorization(self, column: str, output_column: str = "category") -> "PipelineBuilder":
        """Apply row-wise value categorization UDF.

        Args:
            column: Name of the input numeric column.
            output_column: Name for the output column.

        Returns:
            Self for method chaining.
        """
        self._ensure_dataframe()
        logger.info("Applying categorization: %s -> %s", column, output_column)
        self._df = self._df.with_column(output_column, categorize_value(col(column)))
        return self

    def apply_hashing(self, column: str, output_column: str = "hash") -> "PipelineBuilder":
        """Apply row-wise hash computation UDF.

        Args:
            column: Name of the input text column.
            output_column: Name for the output column.

        Returns:
            Self for method chaining.
        """
        self._ensure_dataframe()
        logger.info("Applying hashing: %s -> %s", column, output_column)
        self._df = self._df.with_column(output_column, compute_hash(col(column)))
        return self

    def apply_tokenization(
        self,
        column: str,
        output_column: str = "tokens",
        language: str = "en",
        min_length: int = 2,
    ) -> "PipelineBuilder":
        """Apply stateful text tokenization UDF using TextProcessor.

        The TextProcessor is initialized once and reused across all rows.
        On a Ray cluster, it runs as an actor pool.

        Args:
            column: Name of the input text column.
            output_column: Name for the output column.
            language: Language code for stopword filtering.
            min_length: Minimum token length to keep.

        Returns:
            Self for method chaining.
        """
        self._ensure_dataframe()
        if self._text_processor is None:
            self._text_processor = TextProcessor(language, min_length=min_length)
        logger.info("Applying tokenization: %s -> %s", column, output_column)
        self._df = self._df.with_column(output_column, self._text_processor.tokenize(col(column)))
        return self

    def apply_token_count(
        self,
        column: str,
        output_column: str = "token_count",
        language: str = "en",
        min_length: int = 2,
    ) -> "PipelineBuilder":
        """Apply stateful token counting UDF.

        Args:
            column: Name of the input text column.
            output_column: Name for the output column.
            language: Language code for stopword filtering.
            min_length: Minimum token length to keep.

        Returns:
            Self for method chaining.
        """
        self._ensure_dataframe()
        if self._text_processor is None:
            self._text_processor = TextProcessor(language, min_length=min_length)
        logger.info("Applying token count: %s -> %s", column, output_column)
        self._df = self._df.with_column(output_column, self._text_processor.count_tokens(col(column)))
        return self

    def filter(self, predicate: str) -> "PipelineBuilder":
        """Apply a filter predicate to the DataFrame.

        Args:
            predicate: SQL-like filter expression string.

        Returns:
            Self for method chaining.
        """
        self._ensure_dataframe()
        logger.info("Applying filter: %s", predicate)
        self._df = self._df.where(predicate)
        return self

    def select(self, *columns: str) -> "PipelineBuilder":
        """Select specific columns from the DataFrame.

        Args:
            *columns: Column names to keep.

        Returns:
            Self for method chaining.
        """
        self._ensure_dataframe()
        logger.info("Selecting columns: %s", columns)
        self._df = self._df.select(*columns)
        return self

    def build(self) -> DataFrame:
        """Return the constructed lazy DataFrame.

        Returns:
            The lazy DataFrame with all transformations applied.

        Raises:
            ValueError: If no data has been loaded.
        """
        self._ensure_dataframe()
        return self._df

    def _ensure_dataframe(self) -> None:
        """Verify that data has been loaded."""
        if self._df is None:
            raise ValueError("No data loaded. Call read_csv(), read_parquet(), or read_data() first.")
