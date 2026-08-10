"""Shared helpers: path resolution, config loading, logging setup."""
from __future__ import annotations

import logging
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def ensure_dir(path: Path) -> Path:
    """Create a directory (and parents) if needed, returning the path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_from_project_root(path: str | Path) -> Path:
    """Resolve a config path against the repo root.

    Absolute paths pass through untouched; relative paths are anchored to
    PROJECT_ROOT so the pipeline works regardless of the current working dir.
    """
    p = Path(path)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Load the YAML config, anchoring relative paths to the repo root."""
    path = resolve_from_project_root(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path) as f:
        return yaml.safe_load(f)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure leveled, readable logging for pipeline runs."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
