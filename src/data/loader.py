"""
Dataset loading with local caching.

Loads prompt datasets from HuggingFace Hub or local JSONL files and
caches them locally to avoid repeated downloads.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CACHE_DIR = Path("dataset_cache")


def load_dataset_rows(
    ds_name: str,
    column: str,
    category: str | None = None,
    split: str = "test",
    max_rows: int | None = None,
    cache_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Load a dataset and return rows as a list of dicts.

    Supports HuggingFace dataset identifiers (e.g. ``"alespalla/chatbot_instruction_prompts"``)
    and local JSONL files. Downloads are cached to ``dataset_cache/`` so subsequent
    runs skip the network fetch.

    Args:
        ds_name: HuggingFace dataset name or path to a local JSONL file.
        column: Column name containing prompt text (validated on load).
        category: Optional dataset config/category name.
        split: Dataset split to load (default ``"test"``).
        max_rows: Limit the number of rows returned. ``None`` returns all.
        cache_dir: Directory for the local cache. Defaults to ``./dataset_cache``.

    Returns:
        List of row dicts, each containing at least the ``column`` key.

    Raises:
        FileNotFoundError: If a local file path is given but does not exist.
        KeyError: If the specified ``column`` is missing from the dataset rows.
    """
    cache_dir = cache_dir or CACHE_DIR

    # Local JSONL file
    if os.path.isfile(ds_name):
        logger.info("Loading dataset from local file: %s", ds_name)
        rows = _load_local(ds_name)
    else:
        rows = _load_hf_cached(ds_name, category, split, cache_dir)

    # Validate column
    if rows and column not in rows[0]:
        available = list(rows[0].keys())
        raise KeyError(
            f"Column '{column}' not found in dataset. Available columns: {available}"
        )

    if max_rows is not None:
        rows = rows[:max_rows]

    logger.info("Loaded %d rows from dataset '%s'", len(rows), ds_name)
    return rows


def _load_local(path: str) -> list[dict[str, Any]]:
    """Load rows from a local JSON or JSONL file."""
    with open(path, "r", encoding="utf-8") as f:
        content = f.read().strip()
    # Try JSON array first, fall back to JSONL
    try:
        data = json.loads(content)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass
    return [json.loads(line) for line in content.splitlines() if line.strip()]


def _load_hf_cached(
    ds_name: str,
    category: str | None,
    split: str,
    cache_dir: Path,
) -> list[dict[str, Any]]:
    """Load from HuggingFace with a local JSONL cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    parts = [ds_name.replace("/", "_")]
    if category:
        parts.append(category)
    parts.append(split)
    cache_file = cache_dir / (("-".join(parts)) + ".jsonl")

    if cache_file.exists():
        logger.info("Loading cached dataset: %s", cache_file)
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    logger.info("Downloading dataset: %s/%s/%s", ds_name, category or "_", split)
    from datasets import load_dataset  # lazy import

    dataset = load_dataset(ds_name, category, split=split)
    rows = [example for example in dataset]

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    return rows
