"""
Throughput tracking for bulk inference.

Collects timing data and generates a summary report at the end of a run.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class ThroughputTracker:
    """Tracks completions, tokens, and elapsed time during a bulk run."""

    num_completions: int = 0
    num_tokens: int = 0
    _start_time: float = field(default_factory=time.time)

    def record_completion(self, tokens: int = 1) -> None:
        """Record a completed job.

        Args:
            tokens: Number of tokens generated for this completion.
        """
        self.num_completions += 1
        self.num_tokens += tokens

    @property
    def elapsed(self) -> float:
        """Seconds since tracking started."""
        return time.time() - self._start_time

    @property
    def completions_per_minute(self) -> float:
        """Average completions per minute."""
        elapsed = self.elapsed
        if elapsed <= 0:
            return 0.0
        return self.num_completions / (elapsed / 60.0)

    @property
    def tokens_per_second(self) -> float:
        """Average output tokens per second."""
        elapsed = self.elapsed
        if elapsed <= 0:
            return 0.0
        return self.num_tokens / elapsed

    def summary(self) -> str:
        """Return a human-readable summary string."""
        return (
            f"Completions: {self.num_completions} | "
            f"Tokens: {self.num_tokens} | "
            f"Elapsed: {self.elapsed:.1f}s | "
            f"Completions/min: {self.completions_per_minute:.1f} | "
            f"Tokens/s: {self.tokens_per_second:.1f}"
        )
