"""
Configuration loader.

Reads YAML config files and merges them with CLI argument overrides.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Parsed configuration as a nested dict.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    logger.info("Loaded configuration from %s", config_path)
    return config


def apply_overrides(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Apply flat key=value overrides to a nested config dict.

    Keys use dot notation (e.g. ``"generation.temperature"`` sets
    ``config["generation"]["temperature"]``).

    Args:
        config: Base configuration dict.
        overrides: Flat dict of ``dotted_key -> value`` overrides.

    Returns:
        Updated config dict (modified in-place and returned).
    """
    for dotted_key, value in overrides.items():
        keys = dotted_key.split(".")
        target = config
        for k in keys[:-1]:
            target = target.setdefault(k, {})
        target[keys[-1]] = value
        logger.debug("Override: %s = %s", dotted_key, value)
    return config
