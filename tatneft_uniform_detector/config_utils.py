"""Hydra configuration loading utilities."""

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from tatneft_uniform_detector.constants import ConfigConstanst


def load_config(
    overrides: list[str] | None = None,
    config_dir: Path | None = None,
    config_name: str = ConfigConstanst.DEFAULT_CONFIG_NAME.value,
) -> DictConfig:
    """Compose the hierarchical Hydra configuration with optional overrides."""
    resolved_dir = (config_dir or ConfigConstanst.DEFAULT_CONFIG_DIR.value).resolve()
    with initialize_config_dir(version_base=None, config_dir=str(resolved_dir)):
        return compose(config_name=config_name, overrides=overrides or [])
