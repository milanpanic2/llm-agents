import logging
import time
from collections.abc import Generator
from contextlib import contextmanager

from opentelemetry import metrics

logger = logging.getLogger(__name__)


_meter = metrics.get_meter("llm-agents")


LLM_TOKENS_TOTAL = _meter.create_counter(
    "llm_tokens",
    description="LLM tokens, labelled by model and direction (input/output)",
)
LLM_REQUEST_DURATION = _meter.create_histogram(
    "llm_request_duration", unit="s",
    description="LLM request wall time, labelled by model",
)


@contextmanager
def record_duration(histogram, attributes: dict | None = None) -> Generator[None]:
    """Time the wrapped block and record the elapsed seconds into `histogram`.
    Sync context manager, but fine to wrap an awaited call -- it just measures
    wall time around whatever runs inside the `with`."""
    started = time.perf_counter()
    try:
        yield
    finally:
        histogram.record(time.perf_counter() - started, attributes or {})
