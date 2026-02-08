#!/usr/bin/env python3
"""Run the Distributed UDF Processing pipeline.

Main entry point for executing the full workflow: read data, apply UDFs,
and write or display results.

Usage:
    python scripts/run_pipeline.py --config config/pipeline_config.yaml
    python scripts/run_pipeline.py --input examples/sample_data.csv --show
    python scripts/run_pipeline.py --input data.parquet --output output/ --runner ray
    python scripts/run_pipeline.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline.builder import PipelineBuilder
from src.execution.runner import configure_runner
from src.execution.collector import collect_results, write_results, show_results
from src.monitoring.debugger import explain_plan

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load pipeline configuration from a YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to pipeline configuration YAML file.",
    )
    parser.add_argument(
        "--input", type=str, default=None,
        help="Input data file path (overrides config).",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output directory path (overrides config).",
    )
    parser.add_argument(
        "--runner", type=str, choices=["native", "ray"], default=None,
        help="Execution runner (overrides config).",
    )
    parser.add_argument(
        "--ray-address", type=str, default=None,
        help="Ray cluster address (only used with --runner ray).",
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Display results instead of writing to storage.",
    )
    parser.add_argument(
        "--explain", action="store_true",
        help="Show the query execution plan before running.",
    )
    parser.add_argument(
        "--preview-rows", type=int, default=8,
        help="Number of rows to preview (default: 8).",
    )
    args = parser.parse_args()

    # Load config (if provided)
    config = {}
    if args.config:
        logger.info("Loading config from: %s", args.config)
        config = load_config(args.config)

    # Resolve settings (CLI args override config)
    input_path = args.input or config.get("data", {}).get("input_path", "examples/sample_data.csv")
    output_path = args.output or config.get("data", {}).get("output_path", "output/")
    runner = args.runner or config.get("execution", {}).get("runner", "native")
    ray_address = args.ray_address or config.get("execution", {}).get("ray_address")
    output_format = config.get("data", {}).get("output_format", "parquet")
    compression = config.get("data", {}).get("compression", "snappy")
    preview_rows = args.preview_rows

    # Step 1: Configure the execution runner
    logger.info("Step 1: Configuring %s runner", runner)
    configure_runner(runner=runner, ray_address=ray_address)

    # Step 2: Build the processing pipeline
    logger.info("Step 2: Building pipeline from %s", input_path)
    builder = PipelineBuilder(config)

    df = (
        builder
        .read_data(input_path)
        .apply_text_normalization("text")
        .apply_hashing("text")
        .apply_tokenization("text")
        .apply_token_count("text")
        .build()
    )

    # Step 3: Optionally explain the query plan
    if args.explain:
        logger.info("Step 3: Query execution plan")
        explain_plan(df)
        print()

    # Step 4: Execute and output results
    if args.show:
        logger.info("Step 4: Displaying results")
        show_results(df, n=preview_rows)
    else:
        logger.info("Step 4: Writing results to %s", output_path)
        written = write_results(
            df,
            output_path=output_path,
            format=output_format,
            compression=compression,
        )
        written_files = written.collect()
        logger.info("Written files:")
        written_files.show()

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
