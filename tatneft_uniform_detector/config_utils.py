"""Hydra configuration loading utilities."""

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
DEFAULT_CONFIG_NAME = "config"


def load_config(
    overrides: list[str] | None = None,
    config_dir: Path | None = None,
    config_name: str = DEFAULT_CONFIG_NAME,
) -> DictConfig:
    """Compose the hierarchical Hydra configuration with optional overrides."""
    resolved_dir = (config_dir or DEFAULT_CONFIG_DIR).resolve()
    with initialize_config_dir(version_base=None, config_dir=str(resolved_dir)):
        return compose(config_name=config_name, overrides=overrides or [])
