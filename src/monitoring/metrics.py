"""Custom UDF metrics tracking.

Daft provides a metrics API (daft.udf.metrics.increment_counter) that allows
UDFs to emit custom counters during execution. These counters are collected
and aggregated, providing observability into UDF behavior.

Metrics are only recorded during UDF execution. Calling increment_counter
outside a UDF context emits a warning.
"""

import logging
from collections.abc import Mapping

from daft.udf.metrics import increment_counter

logger = logging.getLogger(__name__)


def track_udf_metrics(
    name: str,
    amount: int = 1,
    description: str | None = None,
    attributes: Mapping[str, str] | None = None,
) -> None:
    """Increment a custom UDF metric counter.

    Call this inside a UDF function to track custom metrics such as
    tokens processed, API calls made, or errors encountered.

    Args:
        name: Metric name (e.g., "tokens_processed", "api_calls").
        amount: Increment value (default: 1).
        description: Human-readable description of the metric.
        attributes: Key-value tags for metric categorization.

    Example:
        >>> @daft.func
        ... def my_udf(text: str) -> str:
        ...     track_udf_metrics("rows_processed", description="Total rows handled")
        ...     return text.upper()
    """
    increment_counter(
        name=name,
        amount=amount,
        description=description,
        attributes=attributes,
    )
