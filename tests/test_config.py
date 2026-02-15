"""Tests for configuration loading."""

import tempfile
from pathlib import Path

import pytest
import yaml

from src.utils.config import apply_overrides, load_config


class TestLoadConfig:

    def test_load_valid_config(self, tmp_path: Path):
        cfg_file = tmp_path / "test.yaml"
        cfg_file.write_text(yaml.dump({"model": {"dir": "/some/path"}, "batch": 32}))
        result = load_config(cfg_file)
        assert result["model"]["dir"] == "/some/path"
        assert result["batch"] == 32

    def test_load_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path/config.yaml")


class TestApplyOverrides:

    def test_flat_override(self):
        cfg = {"generation": {"temperature": 1.0}}
        apply_overrides(cfg, {"generation.temperature": 0.5})
        assert cfg["generation"]["temperature"] == 0.5

    def test_nested_creation(self):
        cfg = {}
        apply_overrides(cfg, {"a.b.c": 42})
        assert cfg["a"]["b"]["c"] == 42
