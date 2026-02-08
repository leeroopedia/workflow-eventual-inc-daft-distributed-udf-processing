"""Pipeline construction and orchestration.

This module handles building the DataFrame pipeline by chaining
UDF applications with standard DataFrame operations.
"""

from src.pipeline.builder import PipelineBuilder

__all__ = ["PipelineBuilder"]
