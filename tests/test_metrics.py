"""Tests for throughput tracker."""

import time

from src.utils.metrics import ThroughputTracker


class TestThroughputTracker:

    def test_initial_state(self):
        tracker = ThroughputTracker()
        assert tracker.num_completions == 0
        assert tracker.num_tokens == 0

    def test_record_completion(self):
        tracker = ThroughputTracker()
        tracker.record_completion(tokens=50)
        assert tracker.num_completions == 1
        assert tracker.num_tokens == 50
        tracker.record_completion(tokens=30)
        assert tracker.num_completions == 2
        assert tracker.num_tokens == 80

    def test_summary_format(self):
        tracker = ThroughputTracker()
        tracker.record_completion(tokens=10)
        summary = tracker.summary()
        assert "Completions: 1" in summary
        assert "Tokens: 10" in summary
