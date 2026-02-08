"""Runner configuration for native and Ray execution.

Daft supports two execution backends:
- Native: Multi-threaded execution on a single machine (default).
- Ray: Distributed execution across a Ray cluster.

The same pipeline code works with both runners. Switch to Ray when your
data or compute requirements exceed a single machine.
"""

import logging

import daft

logger = logging.getLogger(__name__)


def configure_runner(
    runner: str = "native",
    ray_address: str | None = None,
    noop_if_initialized: bool = True,
) -> None:
    """Configure the Daft execution runner.

    Args:
        runner: Execution backend. Either "native" (default) or "ray".
        ray_address: Ray cluster address. Only used when runner is "ray".
            If None, connects to or starts a local Ray instance.
        noop_if_initialized: If True, skip re-initialization when the runner
            is already configured. Prevents errors from calling set_runner
            multiple times.

    Raises:
        ValueError: If runner is not "native" or "ray".

    Example:
        >>> configure_runner("native")             # Local multi-threaded
        >>> configure_runner("ray")                 # Local Ray instance
        >>> configure_runner("ray", "ray://host:10001")  # Remote Ray cluster
    """
    runner = runner.lower()

    if runner == "native":
        logger.info("Configuring native (multi-threaded) runner")
        daft.set_runner_native()
    elif runner == "ray":
        logger.info("Configuring Ray runner (address=%s)", ray_address)
        daft.set_runner_ray(
            address=ray_address,
            noop_if_initialized=noop_if_initialized,
        )
    else:
        raise ValueError(f"Unknown runner: '{runner}'. Must be 'native' or 'ray'.")

    logger.info("Runner configured: %s", runner)
