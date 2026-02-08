"""Result collection and output utilities.

Functions for materializing lazy DataFrames through collection,
writing to storage, or displaying previews.
"""

import logging
from pathlib import Path

from daft import DataFrame

logger = logging.getLogger(__name__)


def collect_results(df: DataFrame, num_preview_rows: int = 8) -> DataFrame:
    """Collect (materialize) all results into memory.

    This triggers execution of the entire lazy query plan.

    Args:
        df: Lazy DataFrame to materialize.
        num_preview_rows: Number of rows to preview in the result.

    Returns:
        Materialized DataFrame with all results in memory.

    Example:
        >>> result = collect_results(df)
        >>> print(result)
    """
    logger.info("Collecting results (preview_rows=%d)...", num_preview_rows)
    result = df.collect(num_preview_rows=num_preview_rows)
    logger.info("Collection complete")
    return result


def write_results(
    df: DataFrame,
    output_path: str,
    format: str = "parquet",
    compression: str = "snappy",
    write_mode: str = "overwrite",
) -> DataFrame:
    """Write DataFrame results to storage.

    Args:
        df: DataFrame to write (can be lazy; will be materialized during write).
        output_path: Output directory path (local, s3://, or gs://).
        format: Output format. Either "parquet" or "csv".
        compression: Compression codec for Parquet (ignored for CSV).
        write_mode: Write mode: "append", "overwrite", or "overwrite-partitions".

    Returns:
        DataFrame containing the paths of written files.

    Raises:
        ValueError: If format is not "parquet" or "csv".

    Example:
        >>> written = write_results(df, "output/", format="parquet")
        >>> written.show()  # Shows paths of written files
    """
    Path(output_path).mkdir(parents=True, exist_ok=True)
    logger.info("Writing results to %s (format=%s, compression=%s)", output_path, format, compression)

    if format == "parquet":
        result = df.write_parquet(
            output_path,
            compression=compression,
            write_mode=write_mode,
        )
    elif format == "csv":
        result = df.write_csv(
            output_path,
            write_mode=write_mode,
        )
    else:
        raise ValueError(f"Unsupported output format: {format}. Use 'parquet' or 'csv'.")

    logger.info("Write complete: %s", output_path)
    return result


def show_results(df: DataFrame, n: int = 8) -> None:
    """Display a preview of the DataFrame results.

    Useful during development to verify pipeline output without
    materializing the full dataset.

    Args:
        df: DataFrame to preview.
        n: Number of rows to display.

    Example:
        >>> show_results(df, n=5)
    """
    logger.info("Showing %d rows...", n)
    df.show(n)
