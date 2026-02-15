"""Tests for dataset loader."""

import json
import tempfile
from pathlib import Path

import pytest

from src.data.loader import load_dataset_rows


class TestLoadDatasetRows:

    def test_load_local_json(self, tmp_path: Path):
        data = [{"prompt": "Hello"}, {"prompt": "World"}]
        f = tmp_path / "test.json"
        f.write_text(json.dumps(data))
        rows = load_dataset_rows(str(f), column="prompt")
        assert len(rows) == 2
        assert rows[0]["prompt"] == "Hello"

    def test_load_local_jsonl(self, tmp_path: Path):
        lines = [json.dumps({"prompt": "A"}), json.dumps({"prompt": "B"})]
        f = tmp_path / "test.jsonl"
        f.write_text("\n".join(lines))
        rows = load_dataset_rows(str(f), column="prompt")
        assert len(rows) == 2

    def test_max_rows(self, tmp_path: Path):
        data = [{"prompt": f"p{i}"} for i in range(100)]
        f = tmp_path / "big.json"
        f.write_text(json.dumps(data))
        rows = load_dataset_rows(str(f), column="prompt", max_rows=10)
        assert len(rows) == 10

    def test_missing_column_raises(self, tmp_path: Path):
        data = [{"text": "Hello"}]
        f = tmp_path / "test.json"
        f.write_text(json.dumps(data))
        with pytest.raises(KeyError, match="Column 'prompt' not found"):
            load_dataset_rows(str(f), column="prompt")
