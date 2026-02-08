"""Batch UDFs using @daft.func.batch.

Batch UDFs process entire columns (Series) at a time instead of individual rows.
They receive daft.Series objects and must return a Series, list, numpy array,
or pyarrow array. The return_dtype parameter is required.

These are preferred when:
- You need vectorized operations for performance (numpy, pyarrow compute)
- Processing benefits from seeing multiple rows at once
- You want to use libraries that operate on arrays/tensors
"""

import logging

import daft
from daft import DataType, Series

logger = logging.getLogger(__name__)


@daft.func.batch(return_dtype=DataType.string())
def batch_normalize(text_series: Series) -> list[str]:
    """Normalize a batch of text strings using vectorized operations.

    Converts to lowercase and strips whitespace for each element in the series.
    This batch version is more efficient than the row-wise equivalent for large datasets.

    Args:
        text_series: A Daft Series of string values.

    Returns:
        List of normalized strings.

    Example:
        >>> df = daft.from_pydict({"text": ["  Hello  ", "WORLD", "  Foo Bar  "]})
        >>> df = df.with_column("clean", batch_normalize(df["text"]))
        >>> df.collect()
    """
    values = text_series.to_pylist()
    return [
        v.strip().lower() if v is not None else ""
        for v in values
    ]


@daft.func.batch(
    return_dtype=DataType.struct({
        "mean": DataType.float64(),
        "min": DataType.float64(),
        "max": DataType.float64(),
        "count": DataType.int64(),
    }),
    unnest=True,
)
def batch_statistics(values: Series) -> list[dict]:
    """Compute summary statistics for a batch of numeric values.

    Returns a struct with mean, min, max, and count for each row's batch.
    Because this uses unnest=True, the struct fields are flattened into
    separate columns in the output DataFrame.

    Args:
        values: A Daft Series of numeric values.

    Returns:
        List of dicts containing summary statistics.

    Example:
        >>> df = daft.from_pydict({"score": [1.0, 2.0, 3.0, 4.0]})
        >>> df = df.select(batch_statistics(df["score"]))
        >>> df.collect()
    """
    py_values = values.to_pylist()
    numeric = [v for v in py_values if v is not None]

    if not numeric:
        stats = {"mean": 0.0, "min": 0.0, "max": 0.0, "count": 0}
    else:
        stats = {
            "mean": sum(numeric) / len(numeric),
            "min": min(numeric),
            "max": max(numeric),
            "count": len(numeric),
        }

    # Return the same stats for every row in the batch
    return [stats for _ in py_values]
