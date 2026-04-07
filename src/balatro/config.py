"""Centralised configuration loader using OmegaConf.

Loads ``config/default.yaml`` as the base and optionally merges a
``config/user.yaml`` overlay on top.  The merged result is cached as
a module-level singleton so that every consumer sees the same values.

Environment variable ``BALATRO_CONFIG_DIR`` overrides the default
search path (project root ``config/``).

Usage
-----
::

    from balatro.config import cfg

    base_w = cfg.regions.base_width
    buy_slots = cfg.action_space.shop_buy_count
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG_DIR = _PROJECT_ROOT / "config"


def _resolve_config_dir() -> Path:
    """Return the configuration directory, respecting env override."""
    env = os.environ.get("BALATRO_CONFIG_DIR")
    if env:
        return Path(env)
    return _DEFAULT_CONFIG_DIR


def load_config(
    config_dir: Path | str | None = None,
    overrides: dict[str, Any] | None = None,
) -> DictConfig:
    """Load, merge, and return the application configuration.

    Parameters
    ----------
    config_dir:
        Directory containing ``default.yaml`` and optionally
        ``user.yaml``.  Defaults to ``<project_root>/config/``.
    overrides:
        Optional dict merged on top of the file-based config,
        useful for tests and programmatic reconfiguration.

    Returns
    -------
    DictConfig:
        Frozen, merged configuration object.
    """
    cdir = Path(config_dir) if config_dir else _resolve_config_dir()
    default_path = cdir / "default.yaml"

    if not default_path.exists():
        raise FileNotFoundError(
            f"Default configuration not found: {default_path}"
        )

    base: DictConfig = OmegaConf.load(default_path)  # type: ignore[assignment]

    user_path = cdir / "user.yaml"
    if user_path.exists():
        user: DictConfig = OmegaConf.load(user_path)  # type: ignore[assignment]
        base = OmegaConf.merge(base, user)  # type: ignore[assignment]

    if overrides:
        override_cfg = OmegaConf.create(overrides)
        base = OmegaConf.merge(base, override_cfg)  # type: ignore[assignment]

    OmegaConf.set_readonly(base, True)
    return base


def reload_config(
    config_dir: Path | str | None = None,
    overrides: dict[str, Any] | None = None,
) -> DictConfig:
    """Force-reload the global ``cfg`` singleton.

    Primarily for tests that need to verify behaviour under
    alternative configurations.
    """
    global cfg  # noqa: PLW0603
    cfg = load_config(config_dir=config_dir, overrides=overrides)
    return cfg


cfg: DictConfig = load_config()
