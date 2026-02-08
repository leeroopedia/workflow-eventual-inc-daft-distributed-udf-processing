"""UDF definitions for the processing pipeline.

This module contains three types of UDFs:
- Row-wise UDFs (@daft.func): process one row at a time
- Batch UDFs (@daft.func.batch): process columns/Series at a time
- Class-based UDFs (@daft.cls): stateful UDFs with one-time initialization
"""

from src.udfs.row_wise import normalize_text, categorize_value, compute_hash
from src.udfs.batch import batch_normalize, batch_statistics
from src.udfs.stateful import TextProcessor

__all__ = [
    "normalize_text",
    "categorize_value",
    "compute_hash",
    "batch_normalize",
    "batch_statistics",
    "TextProcessor",
]
