# Daft Distributed UDF Processing

> Define custom Python processing logic as User-Defined Functions (UDFs), apply them to large datasets, and scale execution across distributed compute with optional GPU acceleration.

## Overview

### What is this?

This workflow demonstrates how to extend [Daft](https://github.com/Eventual-Inc/Daft)'s built-in DataFrame operations with custom Python code packaged as UDFs (User-Defined Functions). You define your processing logic in Python, Daft handles the parallelization, batching, and distribution across available compute resources.

### Why use this?

When Daft's built-in expression functions are not enough for your workload, UDFs let you plug in arbitrary Python code while still benefiting from Daft's lazy evaluation, query optimization, and distributed execution. Without UDFs, you would need to manually partition data, manage parallelism, handle serialization, and coordinate GPU scheduling yourself.

### When to use this?

Use this workflow when you need to:

- Run custom ML model inference (PyTorch, TensorFlow, ONNX) on tabular or multimodal data
- Apply domain-specific business logic that cannot be expressed as standard DataFrame operations
- Process data with external libraries (NLP toolkits, computer vision, audio processing)
- Build data enrichment pipelines that call external APIs or services
- Perform GPU-accelerated transformations (embedding generation, image processing)

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-eventual-inc-daft-distributed-udf-processing.git
cd workflow-eventual-inc-daft-distributed-udf-processing
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full pipeline with sample data
python scripts/run_pipeline.py --input examples/sample_data.csv --show

# Run individual UDF examples
python scripts/run_examples.py

# Run with a config file
python scripts/run_pipeline.py --config config/pipeline_config.yaml --show

# Write results to Parquet
python scripts/run_pipeline.py --input examples/sample_data.csv --output output/

# Show the query execution plan before running
python scripts/run_pipeline.py --input examples/sample_data.csv --show --explain
```

---

## Project Structure

```
workflow-eventual-inc-daft-distributed-udf-processing/
├── README.md
├── requirements.txt
├── config/
│   └── pipeline_config.yaml        # Pipeline settings (data paths, resources, runner)
├── src/
│   ├── __init__.py
│   ├── udfs/                        # UDF definitions (the custom processing logic)
│   │   ├── __init__.py
│   │   ├── row_wise.py              # @daft.func UDFs: one row in, one row out
│   │   ├── batch.py                 # @daft.func.batch UDFs: process entire columns
│   │   └── stateful.py             # @daft.cls UDFs: stateful with one-time init
│   ├── pipeline/                    # Pipeline construction
│   │   ├── __init__.py
│   │   └── builder.py              # Fluent API for chaining UDFs with DataFrame ops
│   ├── execution/                   # Runner and result materialization
│   │   ├── __init__.py
│   │   ├── runner.py               # Native / Ray runner configuration
│   │   └── collector.py            # Collect, write, or display results
│   └── monitoring/                  # Observability and debugging
│       ├── __init__.py
│       ├── debugger.py             # Query plan inspection (explain)
│       └── metrics.py              # Custom UDF metric counters
├── scripts/
│   ├── run_pipeline.py             # Main entry point: end-to-end pipeline
│   └── run_examples.py            # Run individual UDF type examples
├── examples/
│   └── sample_data.csv             # Sample input data for testing
├── tests/
│   └── test_udfs.py               # Unit tests for UDF functions
└── .gitignore
```

**Why this structure?** The repository separates UDF definitions (`src/udfs/`) from pipeline orchestration (`src/pipeline/`) and execution concerns (`src/execution/`). This mirrors how real-world data processing projects are organized: processing logic is independent of how it is scheduled, executed, and monitored. Each UDF type (row-wise, batch, stateful) gets its own file to make the patterns clear and easy to copy.

---

## Configuration

Pipeline behavior is controlled through `config/pipeline_config.yaml` or CLI arguments. CLI arguments override config file values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data.input_path` | Path to input data (local, s3://, gs://) | `examples/sample_data.csv` |
| `data.output_path` | Output directory for results | `output/` |
| `data.output_format` | Output format: `parquet` or `csv` | `parquet` |
| `udf.batch_size` | Max rows per batch for batch UDFs | `1024` |
| `udf.max_retries` | Retry count on UDF failure | `3` |
| `udf.on_error` | Error handling: `raise`, `log`, `ignore` | `raise` |
| `resources.num_gpus` | GPUs per UDF instance (0 = CPU-only) | `0` |
| `resources.max_concurrency` | Max concurrent UDF instances | `4` |
| `execution.runner` | Execution backend: `native` or `ray` | `native` |
| `execution.ray_address` | Ray cluster address (when runner=ray) | `null` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows six steps:

#### 1. Define UDF Functions

Choose the UDF type that matches your processing pattern:

**Row-wise UDFs** (`@daft.func`) — simplest, process one row at a time:

```python
import daft

@daft.func
def normalize_text(text: str) -> str:
    return text.strip().lower()
```

**Batch UDFs** (`@daft.func.batch`) — process entire columns for vectorized performance:

```python
@daft.func.batch(return_dtype=daft.DataType.string())
def batch_normalize(text_series: daft.Series) -> list[str]:
    return [v.strip().lower() for v in text_series.to_pylist()]
```

**Stateful class UDFs** (`@daft.cls`) — expensive init runs once, methods reuse state:

```python
@daft.cls
class TextProcessor:
    def __init__(self, model_path: str):
        self.model = load_model(model_path)  # Runs once per worker

    def predict(self, text: str) -> str:
        return self.model(text)  # Runs per row
```

#### 2. Configure Resource Requirements

Declare resources in the UDF decorator:

```python
@daft.cls(gpus=1, max_concurrency=4)
class GpuModel:
    def __init__(self):
        import torch
        self.model = torch.load("model.pt").cuda()
    ...
```

#### 3. Build the DataFrame Pipeline

Chain UDFs with standard DataFrame operations:

```python
from daft import col

df = daft.read_csv("data.csv")
df = df.where(col("text").is_not_null())          # Filter first
df = df.with_column("clean", normalize_text(col("text")))
df = df.with_column("prediction", model.predict(col("clean")))
```

#### 4. Enable Distributed Execution (Optional)

Switch to Ray for cluster-level scale:

```python
daft.set_runner_ray(address="ray://cluster:10001")
```

Or via CLI:
```bash
python scripts/run_pipeline.py --runner ray --ray-address ray://cluster:10001
```

#### 5. Execute and Collect Results

```python
df.show()                           # Preview in terminal
df.collect()                        # Materialize in memory
df.write_parquet("output/")         # Stream to storage
```

#### 6. Monitor and Debug

```python
df.explain(show_all=True)           # View optimized query plan
```

Inside UDFs, emit custom metrics:
```python
from daft.udf.metrics import increment_counter

@daft.func
def my_udf(text: str) -> str:
    increment_counter("rows_processed")
    return text.upper()
```

### Advanced Options

```bash
# Show all CLI options
python scripts/run_pipeline.py --help

# Run only specific UDF examples
python scripts/run_examples.py --example row       # Row-wise UDFs
python scripts/run_examples.py --example batch     # Batch UDFs
python scripts/run_examples.py --example stateful  # Stateful UDFs
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python type hints throughout. All UDF functions include docstrings with Args, Returns, and Example sections.

---

## References

- [Daft GitHub Repository](https://github.com/Eventual-Inc/Daft)
- [Daft Documentation](https://docs.daft.ai)
- [UDF Overview](https://docs.daft.ai/en/stable/custom-code/index/)
- [Functions (@daft.func)](https://docs.daft.ai/en/stable/custom-code/func/)
- [Classes and Methods (@daft.cls)](https://docs.daft.ai/en/stable/custom-code/cls/)

---

## License

MIT
