"""Execution and runner configuration.

This module handles configuring the Daft execution backend (native or Ray)
and materializing results through collection or writing to storage.
"""

from src.execution.runner import configure_runner
from src.execution.collector import collect_results, write_results, show_results

__all__ = [
    "configure_runner",
    "collect_results",
    "write_results",
    "show_results",
]
