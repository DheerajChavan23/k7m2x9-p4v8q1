"""In-memory rolling observability metrics for infra and AI telemetry."""

from __future__ import annotations

import threading
from collections import Counter, deque
from typing import Any


def _percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile from a list of latencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    low = int(idx)
    high = min(low + 1, len(ordered) - 1)
    frac = idx - low
    return round(ordered[low] + (ordered[high] - ordered[low]) * frac, 2)


class MetricsRegistry:
    """Thread-safe in-memory registry for FastAPI, LLM, and tool metrics.

    Responsibilities:
        - Track HTTP request count, error count, status codes, and latency p50/p95.
        - Track LLM calls, token usage, LLM errors, agent iterations, and tool metrics.
        - Provide a clean JSON-serializable snapshot for `GET /metrics`.
    """

    def __init__(self, latency_window: int = 1000) -> None:
        """Initialize counters and bounded latency windows.

        Args:
            latency_window: Maximum number of recent request latencies to retain.
        """
        self._lock = threading.Lock()
        self._request_count = 0
        self._error_count = 0
        self._status_codes: Counter[int] = Counter()
        self._latencies_ms: deque[float] = deque(maxlen=latency_window)

        self._llm_calls = 0
        self._llm_errors = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._agent_iterations = 0
        self._tool_calls: Counter[str] = Counter()
        self._tool_errors: Counter[str] = Counter()
        self._skill_invocations: Counter[str] = Counter()

    def record_http_request(self, status_code: int, latency_ms: float) -> None:
        """Record an HTTP request's status code and latency."""
        with self._lock:
            self._request_count += 1
            if status_code >= 500:
                self._error_count += 1
            self._status_codes[status_code] += 1
            self._latencies_ms.append(latency_ms)

    def record_llm_call(
        self,
        input_tokens: int = 0,
        output_tokens: int = 0,
        error: bool = False,
    ) -> None:
        """Record an LLM completion call and its token consumption."""
        with self._lock:
            self._llm_calls += 1
            if error:
                self._llm_errors += 1
            self._input_tokens += max(0, input_tokens)
            self._output_tokens += max(0, output_tokens)

    def record_tool_call(self, tool_name: str, error: bool = False) -> None:
        """Record a tool execution attempt and optional failure."""
        with self._lock:
            self._tool_calls[tool_name] += 1
            if error:
                self._tool_errors[tool_name] += 1

    def record_agent_turn(self, iterations: int, skill_used: str | None) -> None:
        """Record agent loop iterations and optional active skill."""
        with self._lock:
            self._agent_iterations += max(0, iterations)
            if skill_used:
                self._skill_invocations[skill_used] += 1

    def snapshot(self) -> dict[str, Any]:
        """Return a consistent snapshot of all tracked infra and AI metrics.

        Returns:
            Dictionary containing HTTP, LLM, agent, and tool counters.
        """
        with self._lock:
            latencies = list(self._latencies_ms)
            error_rate = (
                round((self._error_count / self._request_count) * 100.0, 2)
                if self._request_count
                else 0.0
            )
            return {
                "http": {
                    "request_count": self._request_count,
                    "error_count": self._error_count,
                    "error_rate_pct": error_rate,
                    "status_codes": {str(k): v for k, v in sorted(self._status_codes.items())},
                    "p50_latency_ms": _percentile(latencies, 50),
                    "p95_latency_ms": _percentile(latencies, 95),
                },
                "ai": {
                    "llm_calls": self._llm_calls,
                    "llm_errors": self._llm_errors,
                    "total_input_tokens": self._input_tokens,
                    "total_output_tokens": self._output_tokens,
                    "agent_iterations": self._agent_iterations,
                    "tool_calls": dict(self._tool_calls),
                    "tool_errors": dict(self._tool_errors),
                    "skill_invocations": dict(self._skill_invocations),
                },
            }
