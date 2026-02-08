"""Query plan inspection and debugging.

Use these utilities to understand how Daft will execute your pipeline.
The explain() function shows the optimized physical plan, which is
helpful for identifying performance bottlenecks and verifying that
filters are pushed down before expensive UDF operations.
"""

import logging

from daft import DataFrame

logger = logging.getLogger(__name__)


def explain_plan(df: DataFrame) -> None:
    """Display the optimized query execution plan.

    Shows the logical plan after Daft's query optimizer has applied
    transformations like predicate pushdown and projection pruning.

    Args:
        df: Lazy DataFrame whose plan to inspect.

    Example:
        >>> explain_plan(df)
        == Optimized Logical Plan ==
        ...
    """
    logger.info("Displaying optimized execution plan")
    df.explain()


def explain_plan_detailed(df: DataFrame) -> None:
    """Display all stages of the query execution plan.

    Shows the unoptimized logical plan, optimized logical plan,
    and physical plan. Useful for understanding exactly what
    optimizations Daft applies.

    Args:
        df: Lazy DataFrame whose plan to inspect.

    Example:
        >>> explain_plan_detailed(df)
        == Unoptimized Logical Plan ==
        ...
        == Optimized Logical Plan ==
        ...
        == Physical Plan ==
        ...
    """
    logger.info("Displaying detailed execution plan (all stages)")
    df.explain(show_all=True)
