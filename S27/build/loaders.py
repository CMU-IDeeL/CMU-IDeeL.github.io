"""UTF-8 YAML loading utilities for S27 course data."""

from pathlib import Path
from typing import Any
import yaml


def load_yaml_file(path: Path) -> dict[str, Any]:
    """Load a UTF-8 YAML file and ensure the top-level value is a mapping."""
    if not path.is_file():
        raise FileNotFoundError(f"YAML data file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level YAML mapping in {path.name}, got {type(data).__name__}")
    return data


def load_all_table_data(data_dir: Path, specs: tuple[Any, ...]) -> dict[str, dict[str, Any]]:
    """Load all configured YAML datasets keyed by spec name."""
    return {spec.name: load_yaml_file(data_dir / spec.yaml_filename) for spec in specs}
