#!/usr/bin/env python3
"""Run individual UDF examples to demonstrate each UDF type.

Usage:
    python scripts/run_examples.py                    # Run all examples
    python scripts/run_examples.py --example row      # Row-wise UDFs only
    python scripts/run_examples.py --example batch    # Batch UDFs only
    python scripts/run_examples.py --example stateful # Stateful UDFs only
    python scripts/run_examples.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import daft
from daft import col

from src.udfs.row_wise import normalize_text, categorize_value, compute_hash
from src.udfs.batch import batch_normalize
from src.udfs.stateful import TextProcessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def example_row_wise() -> None:
    """Demonstrate row-wise UDFs (@daft.func)."""
    print("=" * 60)
    print("Example: Row-wise UDFs (@daft.func)")
    print("=" * 60)

    df = daft.from_pydict({
        "text": [
            "  Hello, World!  ",
            "DAFT is a Distributed DataFrame",
            "  user-defined FUNCTIONS  ",
            None,
        ],
        "score": [0.1, 0.4, 0.7, 0.95],
    })

    print("\n--- Input Data ---")
    df.show()

    # Apply normalize_text
    result = df.with_column("normalized", normalize_text(col("text")))

    # Apply categorize_value
    result = result.with_column("category", categorize_value(col("score")))

    # Apply compute_hash
    result = result.with_column("text_hash", compute_hash(col("text")))

    print("\n--- After Row-wise UDFs ---")
    result.show()


def example_batch() -> None:
    """Demonstrate batch UDFs (@daft.func.batch)."""
    print("=" * 60)
    print("Example: Batch UDFs (@daft.func.batch)")
    print("=" * 60)

    df = daft.from_pydict({
        "text": [
            "  Hello, World!  ",
            "DAFT IS GREAT",
            "  batch processing  ",
        ],
    })

    print("\n--- Input Data ---")
    df.show()

    # Apply batch normalization
    result = df.with_column("batch_clean", batch_normalize(col("text")))

    print("\n--- After Batch Normalization ---")
    result.show()


def example_stateful() -> None:
    """Demonstrate stateful class-based UDFs (@daft.cls)."""
    print("=" * 60)
    print("Example: Stateful UDFs (@daft.cls)")
    print("=" * 60)

    df = daft.from_pydict({
        "text": [
            "Daft is a distributed DataFrame library for Python",
            "User-defined functions scale across Ray clusters",
            "Custom UDFs process data with GPU acceleration",
        ],
    })

    print("\n--- Input Data ---")
    df.show()

    # Initialize the stateful text processor
    processor = TextProcessor("en", min_length=3)

    # Apply tokenization (stateful UDF)
    result = df.with_column("tokens", processor.tokenize(col("text")))
    result = result.with_column("token_count", processor.count_tokens(col("text")))

    print("\n--- After Stateful Tokenization ---")
    result.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--example",
        type=str,
        choices=["row", "batch", "stateful", "all"],
        default="all",
        help="Which example to run (default: all).",
    )
    args = parser.parse_args()

    examples = {
        "row": example_row_wise,
        "batch": example_batch,
        "stateful": example_stateful,
    }

    if args.example == "all":
        for name, func in examples.items():
            func()
            print()
    else:
        examples[args.example]()

    logger.info("Examples complete.")


if __name__ == "__main__":
    main()
